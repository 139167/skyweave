"""Offline interactive viewer for the shared-world 4v4 BVR slice."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..core.bvr_duel import OPTION_NAMES
from ..core.bvr_team import TeamBVREnv
from ..training.bvr_duel import load_option_checkpoint


def _safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def record_team_bvr_episode(
    checkpoint: str | Path,
    *,
    seed: int = 60_007,
    max_time_s: float = 210.0,
    safety_supervisor: bool = True,
) -> dict[str, Any]:
    policy, metadata = load_option_checkpoint(checkpoint)
    policy.eval()
    device = next(policy.parameters()).device
    env = TeamBVREnv(
        seed=seed,
        n_per_side=4,
        max_time_s=max_time_s,
        safety_supervisor=safety_supervisor,
    )
    observations, _ = env.reset(seed=seed)
    frames: list[dict[str, Any]] = []
    trails: list[list[list[float]]] = [[] for _ in range(env.n_agents)]
    while not env.done:
        with torch.no_grad():
            actions = policy.act(
                torch.as_tensor(
                    observations,
                    dtype=torch.float32,
                    device=device,
                ),
                deterministic=True,
            )[0].cpu().numpy()
        observations, rewards, terminated, truncated, info = env.step(actions)
        events = []
        for event in info.get("events", []):
            event_type = str(event.get("type", ""))
            actor = event.get("actor")
            target = event.get("target")
            if event_type == "launch":
                text = f"{actor} LAUNCH → {target}"
            elif event_type == "hit":
                text = f"{actor} HIT {target}"
            elif event_type == "countermeasure":
                text = f"{actor} CHAFF"
            elif event_type == "decoyed":
                text = f"M{event.get('missile_id')} DECOYED"
            elif event_type == "guidance_lost":
                text = f"M{event.get('missile_id')} BALLISTIC"
            else:
                text = event_type.upper()
            events.append({"type": event_type, "text": text, "actor": actor, "target": target})
        for index, agent in enumerate(env.agents):
            trails[index].append(
                [
                    float(agent.position_ned_m[0]),
                    float(agent.position_ned_m[1]),
                    float(agent.position_ned_m[2]),
                ]
            )
        frames.append(
            {
                "t": float(env.time_s),
                "agents": [
                    {
                        "id": i,
                        "team": i // env.n_per_side,
                        "pos": [float(x) for x in agent.position_ned_m],
                        "vel": [float(x) for x in agent.velocity_ned_mps],
                        "alive": bool(agent.alive),
                        "speed": float(agent.speed_mps),
                        "alt": float(agent.altitude_m),
                        "missiles": int(agent.missiles),
                        "flares": int(agent.flares),
                        "option": OPTION_NAMES[
                            int(info["effective_options"][i])
                        ],
                        "requested": OPTION_NAMES[
                            int(info["requested_options"][i])
                        ],
                        "target": int(info["targets"][i]),
                        "rwr": {
                            "scan": bool(env.rwr[i].emitter_warning),
                            "lock": bool(env.rwr[i].lock_warning),
                            "launch": bool(env.rwr[i].launch_warning),
                        },
                    }
                    for i, agent in enumerate(env.agents)
                ],
                "missiles": [
                    {
                        "id": missile.missile_id,
                        "owner": missile.owner_index,
                        "target": missile.target_index,
                        "pos": [float(x) for x in missile.position_ned_m],
                        "alive": bool(missile.alive),
                        "guided": bool(
                            env.missile_guidance.get(
                                missile.missile_id,
                                (False, False, False),
                            )[0]
                        ),
                    }
                    for missile in env.missiles
                ],
                "events": events,
                "alive": list(info["alive"]),
                "launches": env.stats["launches"].tolist(),
                "hits": env.stats["hits"].tolist(),
                "chaff": env.stats["chaff"].tolist(),
            }
        )
        if terminated or truncated:
            break
    return _safe(
        {
            "title": "Skyweave | Sensor-Only 4v4 BVR | Shared Battlefield",
            "model": str(checkpoint),
            "stage": str(metadata.get("stage", "team_policy")),
            "seed": seed,
            "duration": float(env.time_s),
            "termination": env.termination_reason,
            "safetySupervisor": safety_supervisor,
            "launchReactionDelay": float(env.rwr_reaction_delay_s),
            "frames": frames,
        }
    )


def export_team_bvr_interactive(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    seed: int = 60_007,
    max_time_s: float = 210.0,
) -> dict[str, Any]:
    payload = record_team_bvr_episode(
        checkpoint,
        seed=seed,
        max_time_s=max_time_s,
    )
    serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    serialized = serialized.replace("<", "\\u003c")
    html = _HTML.replace("__TEAM_DATA__", serialized)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return {
        "output_path": str(output),
        "bytes": output.stat().st_size,
        "frames": len(payload["frames"]),
        "duration_s": payload["duration"],
        "termination": payload["termination"],
    }


_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Skyweave 4v4 BVR</title>
<style>
:root{--bg:#06101d;--panel:#0d192b;--line:#294464;--text:#e7f1ff;--muted:#88a1c2;--blue:#38bdf8;--red:#fb7185;--green:#68f78b;--amber:#ffc756}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 50% -10%,#142a46 0,#06101d 48%,#030812 100%);color:var(--text);font-family:system-ui,-apple-system,sans-serif;min-height:100vh}
.shell{max-width:1500px;margin:auto;padding:14px 18px}header{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:10px}.brand{flex:1;min-width:340px}.brand h1{margin:0 0 3px;font-size:19px}.brand p{margin:0;color:var(--muted);font-size:11px}
button{color:var(--text);background:#10213a;border:1px solid var(--line);border-radius:7px;padding:8px 12px;cursor:pointer;font-weight:650}.stage{position:relative;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#020912}canvas{display:block;width:100%;aspect-ratio:16/9;background:#030c16}footer{display:flex;align-items:center;gap:12px;margin-top:10px}input{flex:1;accent-color:var(--blue)}.clock{font-family:ui-monospace,Menlo,monospace;font-size:12px;min-width:135px;text-align:right}.tips{color:var(--muted);font-size:11px;margin-top:8px}
</style></head><body><div class="shell"><header><div class="brand"><h1 id="title"></h1><p id="subtitle"></p></div><button id="play">暂停</button><button id="speed">1.0×</button></header>
<div class="stage"><canvas id="c" width="1280" height="720"></canvas></div><footer><input id="time" type="range" min="0" max="1" step="0.01"><span id="clock" class="clock"></span></footer>
<div class="tips">4v4 共享战场 · 8 架共享同一物理世界 · 2 枚中距弹/机 · RWR：S=扫描/L=锁定/M=发射 · 发射告警保留 1 秒反应窗口 · 选项采用稳定控制器</div></div>
<script>
const D=__TEAM_DATA__;const cv=document.getElementById('c'),ctx=cv.getContext('2d'),W=1280,H=720;
const slider=document.getElementById('time'),clock=document.getElementById('clock'),playBtn=document.getElementById('play'),speedBtn=document.getElementById('speed');
slider.max=D.duration;let time=0,playing=true,speed=1,last=0;const frames=D.frames;
document.getElementById('title').textContent=D.title;document.getElementById('subtitle').textContent=`${D.stage} · seed ${D.seed} · result ${D.termination.toUpperCase()} · ${D.frames.length} frames`;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),lerp=(a,b,u)=>a+(b-a)*u;
function frameAt(t){let i=0;while(i+1<frames.length&&frames[i+1].t<t)i++;const a=frames[i],b=frames[Math.min(i+1,frames.length-1)],u=clamp((t-a.t)/Math.max(b.t-a.t,1e-6),0,1);return {i,a,b,u}}
function mixPos(a,b,u){return [lerp(a.pos[0],b.pos[0],u),lerp(a.pos[1],b.pos[1],u)]}
function draw(){
 const f=frameAt(time),a=f.a,b=f.b,u=f.u,fr=u<.5?a:b;ctx.fillStyle='#030c16';ctx.fillRect(0,0,W,H);
 ctx.strokeStyle='#10263f';ctx.lineWidth=1;for(let x=40;x<W;x+=80){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke()}for(let y=40;y<H;y+=80){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke()}
 const sx=x=>clamp(W/2-(x||0)/150000*W*.45,30,W-360),sy=y=>clamp(H/2-(y||0)/100000*H*.42,30,H-30);
 // missiles
 for(const m of b.missiles){if(!m.alive)continue;const x=sx(m.pos[0]),y=sy(m.pos[1]);ctx.fillStyle=m.guided?'#fff':m.owner<4?'#7dd3fc':'#fdba74';ctx.beginPath();ctx.arc(x,y,m.guided?3.4:2.2,0,Math.PI*2);ctx.fill();ctx.fillStyle=m.guided?'#fff':'#64748b';ctx.font='10px monospace';ctx.fillText(`M${m.id}${m.guided?'':' B'}`,x+5,y-4)}
 // aircraft
 for(let j=0;j<8;j++){const s0=a.agents[j],s1=b.agents[j],p=mixPos(s0,s1,u),x=sx(p[0]),y=sy(p[1]),col=s1.team===0?'#38bdf8':'#fb7185';if(!s1.alive){ctx.globalAlpha=.28;ctx.strokeStyle=col;ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.stroke();ctx.globalAlpha=1;continue}
  ctx.fillStyle=col;ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#e7f1ff';ctx.stroke();ctx.fillStyle='#e7f1ff';ctx.font='bold 11px monospace';ctx.fillText(s1.team===0?`B${j}`:`R${j-4}`,x+11,y+4);
  const tags=(s1.rwr.scan?'S':'')+(s1.rwr.lock?'L':'')+(s1.rwr.launch?'M':'');if(tags){ctx.fillStyle=s1.rwr.launch?'#ffc756':s1.rwr.lock?'#fb7185':'#68f78b';ctx.font='9px monospace';ctx.fillText(tags,x-7,y-12)}
 }
 // side panel
 ctx.fillStyle='rgba(8,18,32,.94)';ctx.fillRect(W-345,14,331,H-28);ctx.strokeStyle='#294464';ctx.strokeRect(W-345,14,331,H-28);
 ctx.fillStyle='#e7f1ff';ctx.font='bold 16px system-ui';ctx.fillText(`T+ ${time.toFixed(1)}s`,W-326,42);
 let y=68;for(const [label,team,off] of [['BLUE TEAM',0,0],['RED TEAM',4,4]]){
  ctx.fillStyle=team===0?'#38bdf8':'#fb7185';ctx.font='bold 13px monospace';ctx.fillText(label,W-326,y);y+=20;
  for(let j=off;j<off+4;j++){const ag=b.agents[j],r=ag.rwr;ctx.fillStyle=ag.alive?'#e7f1ff':'#52657d';ctx.font='11px monospace';ctx.fillText(`${team===0?'B':'R'}${j-off} ${ag.alive?'ALIVE':'DOWN '} M${ag.missiles} C${ag.flares} ${ag.option}`,W-318,y);y+=15;
   ctx.fillStyle=r.launch?'#ffc756':r.lock?'#fb7185':r.scan?'#68f78b':'#52657d';ctx.fillText(`   RWR ${r.scan?'SCAN ':''}${r.lock?'LOCK ':''}${r.launch?'LAUNCH':''}${!r.scan&&!r.lock&&!r.launch?'CLEAR':''}`,W-318,y);y+=18}
  y+=8}
 ctx.fillStyle='#88a1c2';ctx.font='bold 12px monospace';ctx.fillText('TEAM TOTALS',W-326,y);y+=18;
 for(const [lbl,arr] of [['LAUNCH',b.launches],['HIT',b.hits],['CHAFF',b.chaff]]){ctx.fillStyle='#88a1c2';ctx.fillText(lbl,W-326,y);ctx.fillStyle='#38bdf8';ctx.fillText(String(arr.slice(0,4).reduce((a,v)=>a+v,0)),W-230,y);ctx.fillStyle='#fb7185';ctx.fillText(String(arr.slice(4).reduce((a,v)=>a+v,0)),W-150,y);y+=17}
 const ev=[];for(let k=Math.max(0,f.i-4);k<=f.i;k++)for(const e of frames[k].events)ev.push(`T+${frames[k].t.toFixed(1)} ${e.text}`);ctx.fillStyle='#ffc756';ctx.font='bold 11px monospace';ctx.fillText('EVENT LOG',W-326,y+12);y+=28;ctx.font='10px monospace';for(const e of ev.slice(-6)){ctx.fillStyle='#b7c7dc';ctx.fillText(e.slice(0,42),W-322,y);y+=14}
 if(time>=D.duration-1e-6){ctx.fillStyle='rgba(2,9,15,.92)';ctx.fillRect(22,H-62,390,42);ctx.strokeStyle='#68f78b';ctx.strokeRect(22,H-62,390,42);ctx.fillStyle='#68f78b';ctx.font='bold 16px monospace';ctx.fillText('RESULT: '+D.termination.toUpperCase(),38,H-35)}
 slider.value=time;clock.textContent=`${time.toFixed(1)} / ${D.duration.toFixed(1)} s`;
}
function tick(ts){if(!last)last=ts;const dt=Math.min((ts-last)/1000,.1);last=ts;if(playing){time+=dt*speed;if(time>=D.duration){time=D.duration;playing=false;playBtn.textContent='重播'}}draw();requestAnimationFrame(tick)}
playBtn.onclick=()=>{if(time>=D.duration){time=0;playing=true}else playing=!playing;playBtn.textContent=playing?'暂停':'播放'};speedBtn.onclick=()=>{speed=speed===1?2:speed===2?4:1;speedBtn.textContent=speed.toFixed(1)+'×'};slider.oninput=e=>{time=Number(e.target.value);playing=false;playBtn.textContent='播放'};requestAnimationFrame(tick);
</script></body></html>"""
