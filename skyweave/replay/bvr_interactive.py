"""Offline interactive BVR replay viewer with global/chase/sensor views."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..core.sensors import SensorConfig
from ..training.policy import load_policy_checkpoint
from .bvr import BVRReplayEpisode, record_bvr_episode, _event_text


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _aircraft_payload(state: Any) -> dict[str, Any]:
    return {
        "pos": [float(value) for value in state.position_ned_m],
        "vel": [float(value) for value in state.velocity_ned_mps],
        "yaw": float(state.yaw_rad),
        "pitch": float(state.pitch_rad),
        "roll": float(state.roll_rad),
        "alt": float(state.altitude_m),
        "speed": float(state.speed_mps),
        "alive": bool(state.alive),
        "health": float(state.health),
        "missiles": int(state.missiles),
        "flares": int(state.flares),
        "load": float(state.load_factor),
        "fuel": float(state.fuel_fraction),
        "ammo": float(state.ammo_fraction),
    }


def build_bvr_interactive_payload(
    episode: BVRReplayEpisode,
    *,
    initial_view: str = "global",
    initial_aircraft: int = 0,
) -> dict[str, Any]:
    frames = []
    for frame in episode.frames:
        events = []
        for event in frame.missile_events:
            events.append(
                {
                    **event,
                    "text": _event_text(event) or "",
                }
            )
        frames.append(
            {
                "t0": float(frame.start_time_s),
                "t1": float(frame.end_time_s),
                "states0": [
                    _aircraft_payload(state) for state in frame.start_states
                ],
                "states1": [
                    _aircraft_payload(state) for state in frame.end_states
                ],
                "missiles0": frame.start_missiles,
                "missiles1": frame.end_missiles,
                "sensors0": frame.start_sensors,
                "sensors1": frame.end_sensors,
                "events": events,
                "rangeKm": float(frame.range_km),
                "terminationReason": frame.termination_reason,
                "reward": float(frame.reward),
                "rewardTerms": frame.reward_terms,
                "weaponMode": frame.weapon_mode,
                "decisionIntent": frame.decision_intent,
            }
        )
    return _json_safe(
        {
            "title": episode.title,
            "policyName": episode.policy_name,
            "duration": float(frames[-1]["t1"]),
            "radarRangeKm": float(episode.tactical.radar_range_km),
            "visualRangeKm": float(episode.tactical.visual_range_km),
            "observationMode": episode.observation_mode,
            "redRole": episode.red_label,
            "sensorConfig": episode.sensor_config or {},
            "initialView": initial_view,
            "initialAircraft": int(initial_aircraft),
            "totalReward": float(episode.total_reward),
            "terminationReason": episode.termination_reason,
            "frames": frames,
        }
    )


def export_bvr_interactive_html(
    episode: BVRReplayEpisode,
    output_path: str | Path,
    *,
    initial_view: str = "global",
    initial_aircraft: str = "blue",
) -> dict[str, Any]:
    if initial_view not in {"global", "chase", "sensor"}:
        raise ValueError("initial_view must be global, chase or sensor.")
    if initial_aircraft not in {"blue", "red"}:
        raise ValueError("initial_aircraft must be blue or red.")
    payload = build_bvr_interactive_payload(
        episode,
        initial_view=initial_view,
        initial_aircraft=0 if initial_aircraft == "blue" else 1,
    )
    serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    serialized = serialized.replace("<", "\\u003c")
    html = _HTML_TEMPLATE.replace("__REPLAY_DATA__", serialized)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return {
        "output_path": str(output),
        "bytes": output.stat().st_size,
        "frames": len(payload["frames"]),
        "duration_s": payload["duration"],
        "views": ["global", "chase", "sensor"],
        "aircraft": ["blue", "red"],
        "initial_view": initial_view,
        "initial_aircraft": initial_aircraft,
    }


def build_bvr_checkpoint_viewer(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    seed: int = 20_006,
    initial_view: str = "global",
    initial_aircraft: str = "blue",
    title: str = "Skyweave | Interactive BVR Replay",
) -> dict[str, Any]:
    policy, metadata = load_policy_checkpoint(checkpoint)
    observation_mode = metadata.get("observation_mode", "privileged")
    sensor_config = (
        SensorConfig(**dict(metadata["sensor_config"]))
        if metadata.get("sensor_config")
        else None
    )
    stage = metadata.get("stage") or "checkpoint"
    env_steps = metadata.get("env_steps")
    step_text = f", {env_steps} steps" if env_steps is not None else ""
    episode = record_bvr_episode(
        policy=policy,
        seed=seed,
        title=title,
        policy_name=f"learned PPO ({stage}{step_text})",
        observation_mode=observation_mode,
        sensor_config=sensor_config,
    )
    return {
        **export_bvr_interactive_html(
            episode,
            output_path,
            initial_view=initial_view,
            initial_aircraft=initial_aircraft,
        ),
        "seed": seed,
        "observation_mode": observation_mode,
        "termination_reason": episode.termination_reason,
    }


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Skyweave Interactive BVR Replay</title>
<style>
  :root {
    --bg:#06101d; --panel:#0d192b; --panel2:#13243d; --line:#294464;
    --text:#e7f1ff; --muted:#88a1c2; --blue:#38bdf8; --red:#fb7185;
    --green:#68f78b; --amber:#ffc756; --ddi:#020d06;
  }
  * { box-sizing:border-box; }
  body {
    margin:0; background:radial-gradient(circle at 50% -10%,#142a46 0,#06101d 48%,#030812 100%);
    color:var(--text); font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
    min-height:100vh;
  }
  .shell { max-width:1500px; margin:0 auto; padding:14px 18px 18px; }
  header { display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin-bottom:10px; }
  .brand { min-width:260px; flex:1; }
  .brand h1 { font-size:19px; margin:0 0 3px; letter-spacing:.2px; }
  .brand p { margin:0; color:var(--muted); font-size:11px; }
  .control-group {
    display:flex; gap:4px; padding:4px; background:#0a1627; border:1px solid var(--line);
    border-radius:10px;
  }
  button {
    color:var(--text); background:transparent; border:0; border-radius:7px; padding:8px 12px;
    cursor:pointer; font-weight:650; font-size:12px;
  }
  button:hover { background:#172b47; }
  button.active { background:#2563eb; color:white; box-shadow:0 0 0 1px #60a5fa inset; }
  button.air-blue.active { background:#0284c7; }
  button.air-red.active { background:#e11d48; }
  button.utility { background:#10213a; border:1px solid var(--line); min-width:72px; }
  .stage {
    position:relative; border:1px solid var(--line); border-radius:12px; overflow:hidden;
    background:#020912; box-shadow:0 18px 55px rgba(0,0,0,.35);
  }
  canvas { display:block; width:100%; height:auto; aspect-ratio:16/9; background:#030c16; }
  .badge {
    position:absolute; right:14px; bottom:12px; padding:6px 10px; border-radius:7px;
    background:rgba(4,12,22,.82); border:1px solid rgba(97,130,170,.5);
    font-size:11px; font-weight:700; letter-spacing:.5px; pointer-events:none;
  }
  footer { display:flex; align-items:center; gap:12px; margin-top:10px; }
  input[type=range] { flex:1; accent-color:var(--blue); }
  .clock { font-family:ui-monospace,Menlo,monospace; min-width:132px; text-align:right; font-size:12px; }
  .tips { color:var(--muted); font-size:11px; margin-top:8px; display:flex; gap:16px; flex-wrap:wrap; }
  kbd { background:#12233b; border:1px solid #345273; border-radius:4px; padding:1px 5px; color:#cfe2fa; }
  @media (max-width:900px) {
    .brand { min-width:100%; }
    button { padding:7px 9px; }
  }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div class="brand">
      <h1 id="title">Skyweave Interactive BVR Replay</h1>
      <p id="subtitle"></p>
    </div>
    <div class="control-group" aria-label="view selector">
      <button data-view="global" class="active">全局</button>
      <button data-view="chase">载机视角</button>
      <button data-view="sensor">载机传感器</button>
    </div>
    <div class="control-group" aria-label="aircraft selector">
      <button data-aircraft="0" class="air-blue active">蓝方载机</button>
      <button data-aircraft="1" class="air-red">红方载机</button>
    </div>
    <button id="playPause" class="utility">暂停</button>
    <button id="speed" class="utility">1.0×</button>
  </header>
  <div class="stage">
    <canvas id="scene" width="1280" height="720"></canvas>
    <div id="modeBadge" class="badge"></div>
  </div>
  <footer>
    <input id="timeline" type="range" min="0" max="1" step="0.01" value="0" aria-label="timeline">
    <span id="clock" class="clock">00:00.0 / 00:00.0</span>
  </footer>
  <div class="tips">
    <span><kbd>1</kbd> 全局</span><span><kbd>2</kbd> 载机视角</span><span><kbd>3</kbd> 载机传感器</span>
    <span><kbd>Q</kbd> 蓝方</span><span><kbd>E</kbd> 红方</span><span><kbd>Space</kbd> 播放/暂停</span>
    <span>离线单文件 · 无需服务器 · 传感器模式不读取目标真值</span>
  </div>
</div>
<script>
const DATA = __REPLAY_DATA__;
const RED_ROLE = DATA.redRole || 'RULE OPPONENT';
const W = 1280, H = 720, ALT_EX = 2.5;
const canvas = document.getElementById('scene');
const ctx = canvas.getContext('2d');
const timeline = document.getElementById('timeline');
const clockEl = document.getElementById('clock');
const playPauseBtn = document.getElementById('playPause');
const speedBtn = document.getElementById('speed');
const badge = document.getElementById('modeBadge');
const frames = DATA.frames;
const BLUE = '#38bdf8', RED = '#fb7185', GREEN = '#68f78b', AMBER = '#ffc756';
const DDI_BG = '#020d06', DDI_GREEN = '#68f78b', DDI_DIM = '#1a6934', DDI_TEXT = '#b7ffc6';
const query = new URLSearchParams(location.search);
let view = query.get('view') || DATA.initialView || 'global';
let selected = query.has('aircraft')
  ? (['red','1'].includes(query.get('aircraft').toLowerCase()) ? 1 : 0)
  : (DATA.initialAircraft || 0);
let playing = query.get('paused') !== '1';
let time = Math.max(0, Number(query.get('t') || 0));
if (!Number.isFinite(time)) time = 0;
time = Math.min(time, DATA.duration);
let lastTs = 0, speed = 1;
if (time >= DATA.duration) { playing = false; }
timeline.max = DATA.duration;
document.getElementById('title').textContent = DATA.title;
document.getElementById('subtitle').textContent =
  `${DATA.policyName} · ${DATA.observationMode.toUpperCase()} · ${frames.length} decision frames`;

function clamp(x,a,b){ return Math.max(a,Math.min(b,x)); }
function lerp(a,b,u){ return a+(b-a)*u; }
function add(a,b){ return [a[0]+b[0],a[1]+b[1],a[2]+b[2]]; }
function sub(a,b){ return [a[0]-b[0],a[1]-b[1],a[2]-b[2]]; }
function mul(a,s){ return [a[0]*s,a[1]*s,a[2]*s]; }
function dot(a,b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
function cross(a,b){ return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]; }
function norm(a){ const n=Math.hypot(a[0],a[1],a[2])||1; return [a[0]/n,a[1]/n,a[2]/n]; }
function wrap(a){ return Math.atan2(Math.sin(a),Math.cos(a)); }
function fmtTime(t){ const m=Math.floor(t/60), s=t-m*60; return `${String(m).padStart(2,'0')}:${s.toFixed(1).padStart(4,'0')}`; }
function clampMag(v,limit){ const n=Math.hypot(v[0],v[1]); if(n<=limit||n<1e-9)return v; return [v[0]*limit/n,v[1]*limit/n]; }
function r4(x){ return Math.round(x*10000)/10000; }

function locate(t){
  for(let i=0;i<frames.length;i++){
    if(t <= frames[i].t1 + 1e-9) return {i,u:clamp((t-frames[i].t0)/Math.max(frames[i].t1-frames[i].t0,1e-6),0,1)};
  }
  return {i:frames.length-1,u:1};
}
function stateAt(frame,u,index){
  const a=frame.states0[index], b=frame.states1[index];
  return {
    pos:[lerp(a.pos[0],b.pos[0],u),lerp(a.pos[1],b.pos[1],u),lerp(a.pos[2],b.pos[2],u)],
    vel:[lerp(a.vel[0],b.vel[0],u),lerp(a.vel[1],b.vel[1],u),lerp(a.vel[2],b.vel[2],u)],
    yaw:lerp(a.yaw,b.yaw,u), pitch:lerp(a.pitch,b.pitch,u), roll:lerp(a.roll,b.roll,u),
    alt:lerp(a.alt,b.alt,u), speed:lerp(a.speed,b.speed,u),
    alive:u<.999?a.alive:b.alive, health:lerp(a.health,b.health,u),
    missiles:Math.round(lerp(a.missiles,b.missiles,u)), flares:Math.round(lerp(a.flares,b.flares,u)),
    load:lerp(a.load,b.load,u), fuel:lerp(a.fuel,b.fuel,u), ammo:lerp(a.ammo,b.ammo,u)
  };
}
function enuFromState(s){
  return [s.pos[1], s.pos[0], -s.pos[2]*ALT_EX];
}
function forwardEnu(s){
  const cp=Math.cos(s.pitch), sp=Math.sin(s.pitch), cy=Math.cos(s.yaw), sy=Math.sin(s.yaw);
  const ned=[cp*cy,cp*sy,-sp];
  return norm([ned[1],ned[0],-ned[2]]);
}
function enuPointFromNed(pos){ return [pos[1],pos[0],-pos[2]*ALT_EX]; }

function makeCamera(position,target){
  const forward=norm(sub(target,position));
  const worldUp=[0,0,1];
  let right=cross(forward,worldUp);
  if(Math.hypot(...right)<1e-6) right=[1,0,0]; else right=norm(right);
  const up=norm(cross(right,forward));
  return {position,forward,right,up,focal:0.90*Math.min(W,H)};
}
function project(cam,p){
  const rel=sub(p,cam.position);
  const depth=dot(rel,cam.forward);
  if(depth<=40) return null;
  return {x:W/2+cam.focal*dot(rel,cam.right)/depth, y:H/2+10-cam.focal*dot(rel,cam.up)/depth, depth};
}
function drawGrid(cam,centerE,centerN,step,halfLines){
  ctx.lineWidth=1;
  ctx.strokeStyle='rgba(67,103,137,.32)';
  for(let i=-halfLines;i<=halfLines;i++){
    const e=centerE+i*step, n=centerN+i*step;
    let a=project(cam,[e,centerN-halfLines*step,0]), b=project(cam,[e,centerN+halfLines*step,0]);
    if(a&&b){ ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke(); }
    a=project(cam,[centerE-halfLines*step,n,0]); b=project(cam,[centerE+halfLines*step,n,0]);
    if(a&&b){ ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke(); }
  }
}
function drawPlaneSymbol(cam,s,color,label,selectedAircraft){
  const p=enuFromState(s), f=forwardEnu(s);
  const tip=project(cam,add(p,mul(f,900)));
  const tail=project(cam,add(p,mul(f,-420)));
  if(!tip||!tail) return;
  let dx=tip.x-tail.x, dy=tip.y-tail.y, n=Math.hypot(dx,dy)||1;
  const px=-dy/n, py=dx/n, cx=(tip.x+tail.x)/2, cy=(tip.y+tail.y)/2;
  const wing=selectedAircraft?18:14;
  if(selectedAircraft){
    ctx.strokeStyle='#fbbf24';ctx.lineWidth=2;ctx.beginPath();ctx.arc(cx,cy,24,0,Math.PI*2);ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(tip.x,tip.y);
  ctx.lineTo(cx+px*wing,cy+py*wing);
  ctx.lineTo(tail.x,tail.y);
  ctx.lineTo(cx-px*wing,cy-py*wing);
  ctx.closePath();
  ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#eff6ff';ctx.lineWidth=1;ctx.stroke();
  ctx.font='bold 11px ui-monospace,monospace';ctx.fillStyle=color;
  ctx.fillText(label,cx+15,cy-15);
}
function planeColor(i){ return i===0?BLUE:RED; }
function planeLabel(i){ return i===0?'BLUE  LEARNER':'RED  RULE'; }

function drawGlobal(base){
  const frame=base.frame, u=base.u;
  const states=[stateAt(frame,u,0),stateAt(frame,u,1)];
  const missiles=missileList(frame,u);
  const pts=states.map(enuFromState).concat(missiles.filter(m=>m.alive).map(m=>enuPointFromNed(m.pos)));
  let minE=Math.min(...pts.map(p=>p[0])), maxE=Math.max(...pts.map(p=>p[0]));
  let minN=Math.min(...pts.map(p=>p[1])), maxN=Math.max(...pts.map(p=>p[1]));
  let minU=Math.min(...pts.map(p=>p[2])), maxU=Math.max(...pts.map(p=>p[2]));
  const center=[(minE+maxE)/2,(minN+maxN)/2,(minU+maxU)/2];
  const span=Math.max(maxE-minE,maxN-minN,(maxU-minU)*ALT_EX,3500);
  const radius=Math.max(2600,0.68*span+1500);
  const dir=norm([1.05,-1.6,1.0]);
  const cam=makeCamera(add(center,mul(dir,radius*2.35)),center);
  const g=ctx.createLinearGradient(0,0,0,H);g.addColorStop(0,'#071323');g.addColorStop(1,'#020711');
  ctx.fillStyle=g;ctx.fillRect(0,0,W,H);
  let step=5000; for(const s of [250,500,1000,2000,5000]){ if(radius/s<=4){step=s;break;} }
  drawGrid(cam,center[0],center[1],step,5);
  // Trails from recorded snapshots.
  for(let ai=0;ai<2;ai++){
    const trail=[];
    for(let j=0;j<=base.frameIndex;j++) trail.push(enuFromState(frames[j].states1[ai]));
    trail.push(enuFromState(states[ai]));
    drawTrail(cam,trail.slice(-420),planeColor(ai),0.75);
  }
  const mt={};
  for(let j=0;j<=base.frameIndex;j++){
    for(const m of frames[j].missiles1||[]){
      if(!m.alive)continue;
      (mt[m.missile_id]??=[]).push(enuPointFromNed(m.position_ned_m));
    }
  }
  for(const m of missiles){
    if(m.alive){
      const arr=(mt[m.missile_id]??=[]); arr.push(enuPointFromNed(m.pos));
      drawTrail(cam,arr.slice(-170),m.owner_index===0?'#7dd3fc':'#fdba74',0.8);
    }
  }
  for(const m of missiles){
    if(!m.alive && !m.showDeath)continue;
    const p=project(cam,enuPointFromNed(m.pos)); if(!p)continue;
    const c=m.owner_index===0?'#7dd3fc':'#fdba74';
    ctx.beginPath();ctx.arc(p.x,p.y,m.alive?5:7,0,Math.PI*2);
    if(m.alive){ctx.fillStyle=c;ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=1;ctx.stroke();}
    else{ctx.strokeStyle=AMBER;ctx.lineWidth=2;ctx.stroke();}
    if(m.alive){ctx.font='bold 10px ui-monospace,monospace';ctx.fillStyle=c;ctx.fillText('M'+m.missile_id,p.x+9,p.y-8);}
  }
  for(let i=0;i<2;i++) drawPlaneSymbol(cam,states[i],planeColor(i),planeLabel(i),i===selected);
  drawGlobalOverlay(frame,states,missiles,base.frameIndex);
}
function drawTrail(cam,trail,color,alpha){
  if(trail.length<2)return;
  for(let j=1;j<trail.length;j++){
    const a=project(cam,trail[j-1]), b=project(cam,trail[j]); if(!a||!b)continue;
    ctx.globalAlpha=alpha*(j/trail.length);
    ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
    ctx.globalAlpha=1;
  }
}
function drawGlobalOverlay(frame,states,missiles,fi){
  ctx.fillStyle='rgba(3,10,18,.82)';ctx.fillRect(18,16,430,58);
  ctx.strokeStyle='#315273';ctx.strokeRect(18,16,430,58);
  ctx.fillStyle='#e7f1ff';ctx.font='bold 14px system-ui';ctx.fillText('GLOBAL VIEW · OMNISCIENT DEBUG',32,38);
  ctx.fillStyle='#8aa5c6';ctx.font='11px ui-monospace,monospace';
  ctx.fillText(`TRUE WORLD · ${missiles.filter(m=>m.alive).length} MISSILE(S) IN FLIGHT`,32,58);
  const ev=eventAt(fi,-1);
  if(ev){
    ctx.fillStyle='rgba(3,10,18,.86)';ctx.fillRect(18,H-61,520,42);ctx.strokeStyle=AMBER;ctx.strokeRect(18,H-61,520,42);
    ctx.fillStyle=AMBER;ctx.font='bold 12px ui-monospace,monospace';ctx.fillText(ev.slice(0,68),30,H-35);
  }
}
function eventAt(frameIndex,aircraftIndex){
  for(let j=frameIndex;j>=Math.max(0,frameIndex-8);j--){
    const list=(aircraftIndex<0?globalEvents[j]:sensorEvents[j][aircraftIndex]);
    if(list&&list.length)return list[0];
  }
  return '';
}

function drawChase(base){
  const frame=base.frame,u=base.u,st=stateAt(frame,u,selected);
  const ownPos=enuFromState(st), fwd=forwardEnu(st);
  const camPos=add(add(ownPos,mul(fwd,-85)),[0,0,26]);
  const cam=makeCamera(camPos,add(add(ownPos,mul(fwd,170)),[0,0,6]));
  const g=ctx.createLinearGradient(0,0,0,H);g.addColorStop(0,'#071426');g.addColorStop(.62,'#122943');g.addColorStop(1,'#07111c');
  ctx.fillStyle=g;ctx.fillRect(0,0,W,H);
  drawGrid(cam,ownPos[0],ownPos[1],1000,14);
  const states=[stateAt(frame,u,0),stateAt(frame,u,1)];
  for(const m of missileList(frame,u)){
    if(!m.alive)continue;
    const p=project(cam,enuPointFromNed(m.pos));if(!p)continue;
    const c=m.owner_index===0?'#7dd3fc':'#fdba74';
    ctx.fillStyle=c;ctx.beginPath();ctx.arc(p.x,p.y,4,0,Math.PI*2);ctx.fill();
    ctx.font='9px ui-monospace,monospace';ctx.fillText('M'+m.missile_id,p.x+7,p.y-5);
  }
  for(let i=0;i<2;i++){
    if(i!==selected && !states[i].alive)continue;
    drawPlaneSymbol(cam,states[i],planeColor(i),planeLabel(i),i===selected);
  }
  ctx.fillStyle='rgba(3,10,18,.84)';ctx.fillRect(18,16,470,86);ctx.strokeStyle=planeColor(selected);ctx.strokeRect(18,16,470,86);
  ctx.fillStyle=planeColor(selected);ctx.font='bold 14px system-ui';
  ctx.fillText(`载机视角 · ${selected===0?'蓝方':'红方'} · 外接追踪相机`,32,40);
  ctx.fillStyle='#dbeafe';ctx.font='12px ui-monospace,monospace';
  const hdg=((st.yaw*180/Math.PI)%360+360)%360;
  ctx.fillText(`ALT ${(st.alt/1000).toFixed(2)} km   V ${st.speed.toFixed(0)} m/s   HDG ${hdg.toFixed(1)}°`,32,62);
  ctx.fillText(`LOAD ${st.load.toFixed(1)} g   MSL ${st.missiles}   CHAFF ${st.flares}`,32,81);
  ctx.fillStyle='#8aa5c6';ctx.font='10px ui-monospace,monospace';
  ctx.fillText('SPECTATOR ATTACHED CAMERA · NOT AN ONBOARD SENSOR DISPLAY',510,40);
}

function legacyDrawSensor(base){
  const frame=base.frame,u=base.u,st=stateAt(frame,u,selected);
  const sens=sensorAt(frame,selected,u), track=sens.track||{}, rwr=sens.rwr||{};
  ctx.fillStyle='#010704';ctx.fillRect(0,0,W,H);
  const x0=62,y0=62,size=616,cx=x0+size/2,cy=y0+size/2,half=size/2-12;
  ctx.fillStyle='#000';ctx.fillRect(x0-12,y0-12,size+24,size+24);
  ctx.strokeStyle='#164b28';ctx.lineWidth=2;ctx.strokeRect(x0-12,y0-12,size+24,size+24);
  ctx.fillStyle=DDI_BG;ctx.fillRect(x0,y0,size,size);
  ctx.strokeStyle=DDI_GREEN;ctx.lineWidth=2;ctx.strokeRect(x0,y0,size,size);
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 12px ui-monospace,monospace';
  ctx.fillText('TWS',cx-half+10,cy-half+18);ctx.fillText('AUTO',cx+half-46,cy-half+18);
  ctx.fillStyle=DDI_DIM;ctx.font='10px ui-monospace,monospace';
  ctx.fillText(`${selected===0?'BLUE':'RED'} · ${DATA.radarRangeKm} KM · HEADING UP`,x0,y0-22);
  for(let k=1;k<=4;k++){
    const h=half*k/4;
    ctx.strokeStyle=k===4?DDI_GREEN:DDI_DIM;ctx.lineWidth=k===4?2:1;
    ctx.strokeRect(cx-h,cy-h,h*2,h*2);
    ctx.fillStyle=DDI_GREEN;ctx.font='9px ui-monospace,monospace';
    ctx.fillText(String(Math.round(DATA.radarRangeKm*k/4)),cx+4,cy-h-4);
  }
  ctx.strokeStyle=DDI_DIM;ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(cx-half,cy);ctx.lineTo(cx+half,cy);ctx.moveTo(cx,cy-half);ctx.lineTo(cx,cy+half);ctx.stroke();
  ctx.beginPath();ctx.arc(cx,cy,half*.52,0,Math.PI*2);ctx.stroke();
  for(let i=0;i<24;i++){
    const a=-Math.PI/2+i*Math.PI/12, dx=Math.cos(a),dy=Math.sin(a),edge=half/Math.max(Math.abs(dx),Math.abs(dy));
    ctx.beginPath();ctx.moveTo(cx+dx*(edge-6),cy+dy*(edge-6));ctx.lineTo(cx+dx*(edge+3),cy+dy*(edge+3));ctx.stroke();
  }
  const compass=[['N',0],['E',Math.PI/2],['S',Math.PI],['W',-Math.PI/2]];
  ctx.font='bold 11px ui-monospace,monospace';ctx.fillStyle=DDI_GREEN;
  for(const [lab,bearing] of compass){
    const rel=wrap(bearing-st.yaw), a=-Math.PI/2+rel, dx=Math.cos(a),dy=Math.sin(a),edge=half/Math.max(Math.abs(dx),Math.abs(dy));
    ctx.fillText(lab,cx+dx*(edge+13)-4,cy+dy*(edge+13)+4);
  }
  function toScope(pos){
    const rn=pos[0]-st.pos[0], re=pos[1]-st.pos[1];
    const f=rn*Math.cos(st.yaw)+re*Math.sin(st.yaw);
    const r=-rn*Math.sin(st.yaw)+re*Math.cos(st.yaw);
    const scale=half/(DATA.radarRangeKm*1000);
    let dx=r*scale,dy=-f*scale,limit=half-7,ov=Math.max(Math.abs(dx),Math.abs(dy));
    if(ov>limit){dx*=limit/ov;dy*=limit/ov;}
    return [cx+dx,cy+dy];
  }
  const tp=track.position_ned_m||null, valid=!!track.valid&&!!tp;
  if(valid){
    const [tx,ty]=toScope(tp), rel=[tp[0]-st.pos[0],tp[1]-st.pos[1],tp[2]-st.pos[2]], rng=Math.hypot(...rel)/1000;
    const sigma=track.position_sigma_m??0,unc=clamp(sigma/(DATA.radarRangeKm*1000)*half,3,42);
    ctx.strokeStyle=AMBER;ctx.lineWidth=1;ctx.beginPath();ctx.arc(tx,ty,unc,0,Math.PI*2);ctx.stroke();
    if(track.velocity_ned_mps){
      const rv=[track.velocity_ned_mps[0]-st.vel[0],track.velocity_ned_mps[1]-st.vel[1]];
      const fv=rv[0]*Math.cos(st.yaw)+rv[1]*Math.sin(st.yaw), rvv=-rv[0]*Math.sin(st.yaw)+rv[1]*Math.cos(st.yaw);
      const sc=half/(DATA.radarRangeKm*1000);
      const [vx,vy]=clampMag([rvv*55*sc,-fv*55*sc],45);
      ctx.strokeStyle=AMBER;ctx.beginPath();ctx.moveTo(tx,ty);ctx.lineTo(tx+vx,ty+vy);ctx.stroke();
    }
    const col=track.lock?DDI_GREEN:AMBER;
    ctx.fillStyle=col;ctx.beginPath();ctx.arc(tx,ty,5,0,Math.PI*2);ctx.fill();ctx.strokeStyle=DDI_TEXT;ctx.stroke();
    if(track.lock){ctx.strokeStyle=DDI_GREEN;ctx.lineWidth=2;ctx.strokeRect(tx-11,ty-11,22,22);}
    ctx.fillStyle=col;ctx.font='bold 11px ui-monospace,monospace';ctx.fillText(`1  ${rng.toFixed(1)}KM`,tx+14,ty-11);
  } else if(tp){
    const [tx,ty]=toScope(tp);ctx.strokeStyle=DDI_DIM;ctx.strokeRect(tx-6,ty-6,12,12);
    ctx.fillStyle=DDI_DIM;ctx.font='10px ui-monospace,monospace';ctx.fillText(`LAST ${Math.round(track.age_s??0)}s`,tx+10,ty-8);
  } else {
    ctx.fillStyle=DDI_DIM;ctx.font='bold 13px ui-monospace,monospace';ctx.fillText('NO RADAR TRACK',cx-52,cy+half*.43);
  }
  // RWR perimeter overlay.
  function rwrPoint(bearing,extra=0){
    const rel=wrap(bearing-st.yaw),a=-Math.PI/2+rel,dx=Math.cos(a),dy=Math.sin(a),edge=half/Math.max(Math.abs(dx),Math.abs(dy));
    return [cx+dx*(edge+extra),cy+dy*(edge+extra),dx,dy,edge];
  }
  if(rwr.emitter_warning){
    const bearing=rwr.bearing_rad??st.yaw, p=rwrPoint(bearing,8+8*(rwr.signal_strength||0));
    ctx.strokeStyle=rwr.lock_warning?'#fb7185':'#ff9f43';ctx.lineWidth=rwr.lock_warning?3:2;
    ctx.beginPath();ctx.moveTo(cx+p[2]*p[4]*.94,cy+p[3]*p[4]*.94);ctx.lineTo(p[0],p[1]);ctx.stroke();
    ctx.font='bold 10px ui-monospace,monospace';ctx.fillText(rwr.lock_warning?'LOCK':'EMIT',p[0]+6,p[1]-5);
  }
  if(rwr.launch_warning){
    const bearing=rwr.launch_bearing_rad??st.yaw, p=rwrPoint(bearing);
    const tip=[p[0]+p[2]*15,p[1]+p[3]*15], bx=cx+p[2]*(p[4]+4),by=cy+p[3]*(p[4]+4);
    ctx.fillStyle='#fb7185';ctx.beginPath();ctx.moveTo(tip[0],tip[1]);ctx.lineTo(bx-p[3]*8,by+p[2]*8);ctx.lineTo(bx+p[3]*8,by-p[2]*8);ctx.closePath();ctx.fill();
    ctx.fillStyle='#fb7185';ctx.fillText('LAUNCH',tip[0]+8,tip[1]+2);
  }
  ctx.fillStyle=DDI_GREEN;ctx.beginPath();ctx.moveTo(cx,cy-13);ctx.lineTo(cx+8,cy+8);ctx.lineTo(cx,cy+4);ctx.lineTo(cx-8,cy+8);ctx.closePath();ctx.fill();
  ctx.strokeStyle=DDI_TEXT;ctx.stroke();
  ctx.fillStyle=DDI_DIM;ctx.font='10px ui-monospace,monospace';
  ctx.fillText('ONBOARD SENSOR ONLY · NO GROUND-TRUTH TARGET',x0+8,y0+size-12);
  legacyDrawSensorSidebar(frame,st,track,rwr,base.frameIndex);
}
function legacyDrawSensorSidebar(frame,st,track,rwr,fi){
  const px=716,py=62,pw=512,ph=632;
  ctx.fillStyle='#020c08';ctx.fillRect(px,py,pw,ph);ctx.strokeStyle='#1d6b37';ctx.lineWidth=1;ctx.strokeRect(px,py,pw,ph);
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 16px ui-monospace,monospace';
  ctx.fillText(`SENSOR STATION · ${selected===0?'BLUE':'RED'}`,px+18,py+27);
  ctx.font='12px ui-monospace,monospace';ctx.fillStyle=DDI_TEXT;
  ctx.fillText(`${selected===0?'LEARNED PPO':RED_ROLE} · ${st.alive?'ALIVE':'DOWN'}`,px+18,py+48);
  ctx.fillText(`ALT ${(st.alt/1000).toFixed(2)} KM   V ${st.speed.toFixed(0)} M/S   ${st.load.toFixed(1)} G`,px+18,py+68);
  const hdg=((st.yaw*180/Math.PI)%360+360)%360;
  ctx.fillText(`HDG ${hdg.toFixed(1)}°   MSL ${st.missiles}   CHAFF ${st.flares}   HP ${Math.round(st.health*100)}%`,px+18,py+88);
  let y=py+118;
  ctx.strokeStyle='#1d6b37';ctx.beginPath();ctx.moveTo(px+14,y);ctx.lineTo(px+pw-14,y);ctx.stroke();y+=22;
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 13px ui-monospace,monospace';ctx.fillText('RADAR TRACK',px+18,y);y+=22;
  const valid=!!track.valid&&!!track.position_ned_m;
  let range='--', closure='--';
  if(valid){
    const rel=sub(track.position_ned_m,st.pos),rn=Math.hypot(...rel),los=mul(rel,1/rn);
    range=(rn/1000).toFixed(2)+' KM';
    if(track.velocity_ned_mps){
      const vv=sub(track.velocity_ned_mps,st.vel);closure=(-dot(vv,los)).toFixed(0)+' M/S';
    }
  }
  const rows=[
    ['STATE',track.lock?'LOCKED':(track.valid?'VALID':(track.position_ned_m?'MEMORY':'NONE'))],
    ['SOURCE',String(track.source||'none').toUpperCase()],
    ['EST RANGE',range],['EST CLOSURE',closure],
    ['TRACK AGE',track.age_s!=null?Number(track.age_s).toFixed(1)+' S':'--'],
    ['QUALITY',Math.round((track.quality||0)*100)+'%'],
    ['POS σ',track.position_sigma_m!=null?Math.round(track.position_sigma_m)+' M':'--'],
    ['VEL σ',track.velocity_sigma_mps!=null?Number(track.velocity_sigma_mps).toFixed(1)+' M/S':'--']
  ];
  ctx.font='12px ui-monospace,monospace';
  for(const [k,v] of rows){ctx.fillStyle=DDI_DIM;ctx.fillText(k,px+20,y);ctx.fillStyle=DDI_TEXT;ctx.fillText(String(v),px+145,y);y+=20;}
  y+=6;ctx.strokeStyle='#1d6b37';ctx.beginPath();ctx.moveTo(px+14,y);ctx.lineTo(px+pw-14,y);ctx.stroke();y+=22;
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 13px ui-monospace,monospace';ctx.fillText('RWR RECEIVER',px+18,y);y+=22;
  let bearing='--';
  if(rwr.launch_warning&&rwr.launch_bearing_rad!=null) bearing=((wrap(rwr.launch_bearing_rad-st.yaw)*180/Math.PI>=0?'+':'')+Math.round(wrap(rwr.launch_bearing_rad-st.yaw)*180/Math.PI)+'°');
  else if(rwr.emitter_warning&&rwr.bearing_rad!=null) bearing=((wrap(rwr.bearing_rad-st.yaw)*180/Math.PI>=0?'+':'')+Math.round(wrap(rwr.bearing_rad-st.yaw)*180/Math.PI)+'°');
  const rr=[
    ['EMITTER',rwr.lock_warning?'LOCK WARNING':(rwr.emitter_warning?'EMITTER':'CLEAR')],
    ['SIGNAL',rwr.emitter_warning?Math.round((rwr.signal_strength||0)*100)+'%':'--'],
    ['LAUNCH',rwr.launch_warning?`YES ${Math.round((rwr.launch_strength||0)*100)}%`:'NO'],
    ['BEARING',bearing],['LAUNCH AGE',rwr.launch_warning&&rwr.launch_age_s!=null?Number(rwr.launch_age_s).toFixed(1)+' S':'--']
  ];
  ctx.font='12px ui-monospace,monospace';
  for(const [k,v] of rr){
    ctx.fillStyle=DDI_DIM;ctx.fillText(k,px+20,y);
    ctx.fillStyle=(k==='LAUNCH'&&String(v).startsWith('YES'))?'#fb7185':((k==='EMITTER'&&String(v).includes('LOCK'))?AMBER:DDI_TEXT);
    ctx.fillText(String(v),px+145,y);y+=20;
  }
  y+=6;ctx.strokeStyle='#1d6b37';ctx.beginPath();ctx.moveTo(px+14,y);ctx.lineTo(px+pw-14,y);ctx.stroke();y+=22;
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 13px ui-monospace,monospace';ctx.fillText('OWN MISSILE TELEMETRY',px+18,y);y+=22;
  const own=(frame.missiles1||[]).filter(m=>m.alive&&m.owner_index===selected);
  ctx.font='12px ui-monospace,monospace';
  if(!own.length){ctx.fillStyle=DDI_DIM;ctx.fillText('NONE',px+22,y);}
  for(const m of own.slice(0,3)){
    const gd=m.datalink_locked?'ILLUM':'BALLISTIC';
    ctx.fillStyle=DDI_GREEN;ctx.fillText(`M${m.missile_id}  ${gd}  AGE ${Number(m.age_s||0).toFixed(1)}S`,px+22,y);y+=20;
  }
  const ev=eventAt(fi,selected);
  const boxY=py+ph-78;
  ctx.fillStyle='#06140b';ctx.fillRect(px+14,boxY,pw-28,62);ctx.strokeStyle=DDI_GREEN;ctx.strokeRect(px+14,boxY,pw-28,62);
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 10px ui-monospace,monospace';ctx.fillText('SENSOR / OWN-SHIP EVENT',px+24,boxY+18);
  ctx.fillStyle=DDI_TEXT;ctx.font='bold 12px ui-monospace,monospace';ctx.fillText((ev||'—').slice(0,52),px+24,boxY+42);
}

function radarMetrics(st,track){
  const pos=track.position_ned_m;
  if(!pos)return {available:false};
  const rel=[pos[0]-st.pos[0],pos[1]-st.pos[1],pos[2]-st.pos[2]];
  const forward=rel[0]*Math.cos(st.yaw)+rel[1]*Math.sin(st.yaw);
  const right=-rel[0]*Math.sin(st.yaw)+rel[1]*Math.cos(st.yaw);
  const rangeM=Math.hypot(...rel), targetAlt=-pos[2];
  const out={
    available:true, rangeKm:rangeM/1000, rangeNm:rangeM/1852,
    ataDeg:Math.atan2(right,forward)*180/Math.PI,
    targetAltM:targetAlt, targetAltKft:targetAlt*3.28084/1000,
    altDiffM:targetAlt-st.alt, altDiffKft:(targetAlt-st.alt)*3.28084/1000,
    mach:null, groundTrackDeg:null, closureMps:null, closureKt:null,
    aspectDeg:null, larReady:false
  };
  if(track.velocity_ned_mps){
    const tv=track.velocity_ned_mps, vv=sub(tv,st.vel), los=mul(rel,1/Math.max(rangeM,1e-6));
    const ts=Math.hypot(...tv), closure=-dot(vv,los);
    out.mach=ts/340.0;
    out.groundTrackDeg=(Math.atan2(tv[1],tv[0])*180/Math.PI+360)%360;
    out.closureMps=closure;out.closureKt=closure*1.94384;
    if(ts>1e-6){
      const dir=mul(tv,1/ts);
      out.aspectDeg=Math.acos(clamp(dot(dir,mul(los,-1)),-1,1))*180/Math.PI;
    }
  }
  out.larReady=!!(track.lock&&out.rangeKm>=5&&out.rangeKm<=60&&out.aspectDeg!=null&&out.aspectDeg<=75&&st.missiles>0);
  return out;
}
function signed(v,d=0){return (v>=0?'+':'')+v.toFixed(d);}
function drawSensor(base){
  const frame=base.frame,u=base.u,st=stateAt(frame,u,selected);
  const sens=sensorAt(frame,selected,u),track=sens.track||{},rwr=sens.rwr||{};
  const metrics=radarMetrics(st,track);
  ctx.fillStyle='#010704';ctx.fillRect(0,0,W,H);
  const x0=54,y0=62,size=620,cx=x0+size/2,cy=y0+size/2,half=size/2;
  const left=x0+38,right=x0+size-30,top=y0+44,bottom=y0+size-56;
  const plotW=right-left,plotH=bottom-top,maxRange=DATA.radarRangeKm,scanHalf=60;
  ctx.fillStyle='#000';ctx.fillRect(x0-10,y0-10,size+20,size+20);
  ctx.strokeStyle='#164b28';ctx.lineWidth=2;ctx.strokeRect(x0-10,y0-10,size+20,size+20);
  ctx.fillStyle=DDI_BG;ctx.fillRect(x0,y0,size,size);
  ctx.strokeStyle=DDI_GREEN;ctx.lineWidth=2;ctx.strokeRect(x0,y0,size,size);
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 13px ui-monospace,monospace';
  ctx.fillText('RDR ATTK',x0+12,y0+21);
  ctx.fillText(track.lock?'TWS/LOCK':(track.valid?'TWS TRK':'SEARCH'),x0+120,y0+21);
  ctx.fillText(`${maxRange} KM`,x0+size-86,y0+21);
  ctx.fillStyle=DDI_DIM;ctx.font='10px ui-monospace,monospace';
  ctx.fillText(`${selected===0?'BLUE':'RED'} · B-SCOPE · RANGE vs ATA`,x0,y0-20);
  ctx.strokeStyle=DDI_GREEN;ctx.lineWidth=1;ctx.strokeRect(left,top,plotW,plotH);
  for(let r=0;r<=4;r++){
    const y=bottom-plotH*r/4;
    ctx.strokeStyle=r===0||r===4?DDI_DIM:'rgba(26,105,52,.75)';
    ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();
    ctx.fillStyle=DDI_GREEN;ctx.font='9px ui-monospace,monospace';
    ctx.fillText(String(Math.round(maxRange*r/4)),right+5,y+3);
  }
  for(const az of [-60,-30,0,30,60]){
    const x=left+(az+scanHalf)/(2*scanHalf)*plotW;
    ctx.strokeStyle=az===-60||az===60?DDI_DIM:'rgba(26,105,52,.65)';
    ctx.setLineDash(az===0?[]:[3,5]);
    ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,bottom);ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle=DDI_GREEN;ctx.font='9px ui-monospace,monospace';
    ctx.fillText((az>0?'+':'')+az,x-12,bottom+15);
  }
  const scanPeriod=Number(DATA.sensorConfig?.radar_scan_period_s||2.0);
  const phase=(time%scanPeriod)/scanPeriod;
  const sweep=phase<.5?phase*2:2-phase*2;
  const sweepX=left+sweep*plotW;
  ctx.strokeStyle='rgba(104,247,139,.32)';ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(sweepX,top);ctx.lineTo(sweepX,bottom);ctx.stroke();ctx.lineWidth=1;
  function bscope(ataDeg,rangeKm){
    return [left+(clamp(ataDeg,-scanHalf,scanHalf)+scanHalf)/(2*scanHalf)*plotW,
      bottom-clamp(rangeKm,0,maxRange)/maxRange*plotH];
  }
  const tp=track.position_ned_m||null,valid=!!track.valid&&!!tp;
  if(valid&&metrics.available){
    const [tx,ty]=bscope(metrics.ataDeg,metrics.rangeKm);
    const unc=clamp((track.position_sigma_m??0)/(maxRange*1000)*plotH,3,26);
    ctx.strokeStyle=AMBER;ctx.lineWidth=1;ctx.beginPath();ctx.arc(tx,ty,unc,0,Math.PI*2);ctx.stroke();
    if(track.velocity_ned_mps){
      const tv=track.velocity_ned_mps,fv=tv[0]*Math.cos(st.yaw)+tv[1]*Math.sin(st.yaw);
      const rv=-tv[0]*Math.sin(st.yaw)+tv[1]*Math.cos(st.yaw),vm=Math.hypot(fv,rv)||1;
      ctx.strokeStyle=AMBER;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(tx,ty);ctx.lineTo(tx+rv/vm*15,ty-fv/vm*15);ctx.stroke();
    }
    const col=track.lock?DDI_GREEN:AMBER;
    if(track.lock){ctx.strokeStyle=DDI_GREEN;ctx.lineWidth=2;ctx.strokeRect(tx-11,ty-11,22,22);}
    ctx.fillStyle=col;ctx.beginPath();ctx.arc(tx,ty,4,0,Math.PI*2);ctx.fill();
    ctx.fillStyle=DDI_TEXT;ctx.font='bold 10px ui-monospace,monospace';ctx.fillText('1',tx+7,ty-9);
    if(metrics.mach!=null)ctx.fillText('M'+metrics.mach.toFixed(2),tx-42,ty-7);
    ctx.fillText('ALT '+metrics.targetAltKft.toFixed(0)+'K',tx+11,ty+10);
    if(track.lock){ctx.fillStyle=DDI_GREEN;ctx.font='bold 9px ui-monospace,monospace';ctx.fillText('LOCKED TRK',tx-27,ty-17);}
  } else if(tp){
    const [tx,ty]=bscope(metrics.ataDeg??0,metrics.rangeKm??0);
    ctx.strokeStyle=DDI_DIM;ctx.strokeRect(tx-6,ty-6,12,12);
    ctx.fillStyle=DDI_DIM;ctx.font='10px ui-monospace,monospace';ctx.fillText(`MEM ${Math.round(track.age_s??0)}S`,tx+10,ty-7);
  } else {
    ctx.fillStyle=DDI_DIM;ctx.font='bold 13px ui-monospace,monospace';ctx.fillText('NO TRACK FILE',left+plotW*.32,top+plotH*.52);
  }
  function rwrPoint(bearing,extra=0){
    const rel=wrap(bearing-st.yaw),a=-Math.PI/2+rel,dx=Math.cos(a),dy=Math.sin(a),edge=half/Math.max(Math.abs(dx),Math.abs(dy));
    return [cx+dx*(edge+extra),cy+dy*(edge+extra),dx,dy,edge];
  }
  if(rwr.emitter_warning){
    const bearing=rwr.bearing_rad??st.yaw,p=rwrPoint(bearing,7+7*(rwr.signal_strength||0));
    ctx.strokeStyle=rwr.lock_warning?'#fb7185':'#ff9f43';ctx.lineWidth=rwr.lock_warning?3:2;
    ctx.beginPath();ctx.moveTo(cx+p[2]*p[4]*.94,cy+p[3]*p[4]*.94);ctx.lineTo(p[0],p[1]);ctx.stroke();
    ctx.font='bold 10px ui-monospace,monospace';ctx.fillText(rwr.lock_warning?'RWR LOCK':'RWR EMIT',p[0]+5,p[1]-5);
  }
  if(rwr.launch_warning){
    const bearing=rwr.launch_bearing_rad??st.yaw,p=rwrPoint(bearing);
    const tip=[p[0]+p[2]*15,p[1]+p[3]*15],bx=cx+p[2]*(p[4]+4),by=cy+p[3]*(p[4]+4);
    ctx.fillStyle='#fb7185';ctx.beginPath();ctx.moveTo(tip[0],tip[1]);ctx.lineTo(bx-p[3]*8,by+p[2]*8);ctx.lineTo(bx+p[3]*8,by-p[2]*8);ctx.closePath();ctx.fill();
    ctx.fillStyle='#fb7185';ctx.fillText('LAUNCH',tip[0]+8,tip[1]+2);
  }
  ctx.fillStyle=DDI_GREEN;ctx.beginPath();
  ctx.moveTo((left+right)/2,bottom+8);ctx.lineTo((left+right)/2-7,bottom+22);ctx.lineTo((left+right)/2,bottom+18);ctx.lineTo((left+right)/2+7,bottom+22);ctx.closePath();ctx.fill();
  const ownHdg=((st.yaw*180/Math.PI)%360+360)%360;
  ctx.fillStyle=DDI_GREEN;ctx.font='10px ui-monospace,monospace';
  ctx.fillText(`OWN M${(st.speed/340).toFixed(2)} ALT ${(st.alt*3.28084/1000).toFixed(1)}K HDG ${ownHdg.toFixed(0)}°`,left+4,bottom+37);
  ctx.fillStyle=DDI_DIM;ctx.fillText('ATA',right-24,bottom+29);
  ctx.fillText('ONBOARD TRACK FILE ONLY · NO GROUND TRUTH',x0+10,y0+size-10);
  drawSensorSidebar(frame,st,track,rwr,metrics,base.frameIndex);
}
function drawSensorSidebar(frame,st,track,rwr,metrics,fi){
  const px=712,py=62,pw=516,ph=632;
  ctx.fillStyle='#020c08';ctx.fillRect(px,py,pw,ph);ctx.strokeStyle='#1d6b37';ctx.lineWidth=1;ctx.strokeRect(px,py,pw,ph);
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 15px ui-monospace,monospace';ctx.fillText(`RDR ATTK / SENSOR · ${selected===0?'BLUE':'RED'}`,px+16,py+24);
  ctx.font='11px ui-monospace,monospace';ctx.fillStyle=DDI_TEXT;
  const hdg=((st.yaw*180/Math.PI)%360+360)%360;
  ctx.fillText(`${selected===0?'LEARNED PPO':RED_ROLE} · ${st.alive?'ALIVE':'DOWN'} · HP ${Math.round(st.health*100)}%`,px+16,py+43);
  ctx.fillText(`OWN M${(st.speed/340).toFixed(2)}  ALT ${(st.alt*3.28084/1000).toFixed(1)}K  HDG ${hdg.toFixed(1)}°  ${st.load.toFixed(1)}G  MSL ${st.missiles}`,px+16,py+60);
  let y=py+82;
  function section(title){ctx.fillStyle=DDI_GREEN;ctx.font='bold 11px ui-monospace,monospace';ctx.fillText(title,px+16,y);y+=18;}
  function row(k,v,color=DDI_TEXT){ctx.font='11px ui-monospace,monospace';ctx.fillStyle=DDI_DIM;ctx.fillText(k,px+18,y);ctx.fillStyle=color;ctx.fillText(String(v),px+156,y);y+=16;}
  ctx.strokeStyle='#1d6b37';ctx.beginPath();ctx.moveTo(px+12,y-6);ctx.lineTo(px+pw-12,y-6);ctx.stroke();
  section('RADAR FORMAT / MODEL CONTROL');
  const scanMode=String(track.scan_mode||'search').toUpperCase();
  row('MODE',scanMode==='STT'?'STT single-target track':'SEARCH sector scan',scanMode==='STT'?DDI_GREEN:DDI_TEXT);
  row('RANGE SCALE',`${DATA.radarRangeKm} KM / ${(DATA.radarRangeKm/1.852).toFixed(0)} NM`);
  row('AZ SCAN','±60°  (ATA axis)');
  row('SCAN BLOCK',`BLOCK ${Number(track.scan_block||0)+1} / ${Number(DATA.sensorConfig?.radar_scan_blocks||6)}`);
  row('BARS / PRF','PD waveform · sector blocks');
  row('SCAN / COAST',`${Number(DATA.sensorConfig?.radar_scan_period_s||2).toFixed(1)}s / ${Number(DATA.sensorConfig?.radar_coast_s||3).toFixed(1)}s`);
  ctx.strokeStyle='#1d6b37';ctx.beginPath();ctx.moveTo(px+12,y-2);ctx.lineTo(px+pw-12,y-2);ctx.stroke();y+=8;
  section('TRACK FILE 1 / 10');
  const state=track.lock?'LOCKED TRACKFILE':(track.valid?'TWS TRACK':(track.position_ned_m?'MEMORY':'NO TRACK'));
  row('STATE',state,track.lock?DDI_GREEN:(track.position_ned_m?DDI_TEXT:DDI_DIM));
  row('SOURCE',String(track.source||'none').toUpperCase());
  row('RNG',metrics.available?`${metrics.rangeKm.toFixed(2)} KM (${metrics.rangeNm.toFixed(1)} NM)`:'--');
  row('ATA',metrics.available?`${signed(metrics.ataDeg,1)}°`:'--');
  row('TGT ALT',metrics.available?`${metrics.targetAltKft.toFixed(1)} KFT (${(metrics.targetAltM/1000).toFixed(2)} KM)`:'--');
  row('TGT MACH',metrics.mach!=null?`M ${metrics.mach.toFixed(2)}`:'--');
  row('VC',metrics.closureMps!=null?`${signed(metrics.closureMps,0)} M/S (${signed(metrics.closureKt,0)} KT)`:'--');
  row('Δ ALT',metrics.available?`${signed(metrics.altDiffKft,1)} KFT (${signed(metrics.altDiffM/1000,2)} KM)`:'--');
  row('GROUND TRACK',metrics.groundTrackDeg!=null?`${metrics.groundTrackDeg.toFixed(0)}°`:'--');
  row('TGT ASPECT',metrics.aspectDeg!=null?`${metrics.aspectDeg.toFixed(0)}°`:'--');
  row('LAR / LAUNCH',metrics.larReady?'IN ENVELOPE':'NO SOLUTION',metrics.larReady?DDI_GREEN:DDI_DIM);
  row('AGE / QUALITY',`${track.age_s!=null?Number(track.age_s).toFixed(1)+'S':'--'} / ${Math.round((track.quality||0)*100)}%`);
  row('PD NOTCH / Q',`${Math.round((track.notch_timer_s||0)*10)/10}S / ${Math.round((track.track_quality||0)*100)}%`,(track.notch_timer_s||0)>0?'#fb7185':DDI_TEXT);
  row('LOOK-DOWN CLUTTER',`${Math.round((track.clutter_strength||0)*100)}%`,(track.clutter_strength||0)>0.25?'#fb7185':DDI_TEXT);
  row('POS σ / VEL σ',`${track.position_sigma_m!=null?Math.round(track.position_sigma_m)+'M':'--'} / ${track.velocity_sigma_mps!=null?Number(track.velocity_sigma_mps).toFixed(1)+'M/S':'--'}`);
  row('MSI OFFBOARD','NONE — not modeled',DDI_DIM);
  ctx.strokeStyle='#1d6b37';ctx.beginPath();ctx.moveTo(px+12,y-2);ctx.lineTo(px+pw-12,y-2);ctx.stroke();y+=8;
  section('RWR RECEIVER (GENERIC)');
  let bearing='--';
  if(rwr.launch_warning&&rwr.launch_bearing_rad!=null)bearing=signed(wrap(rwr.launch_bearing_rad-st.yaw)*180/Math.PI,0)+'°';
  else if(rwr.emitter_warning&&rwr.bearing_rad!=null)bearing=signed(wrap(rwr.bearing_rad-st.yaw)*180/Math.PI,0)+'°';
  row('EMITTER',rwr.lock_warning?'LOCK WARNING':(rwr.emitter_warning?'EMITTER':'CLEAR'),rwr.lock_warning?'#fb7185':DDI_TEXT);
  row('SIGNAL',rwr.emitter_warning?Math.round((rwr.signal_strength||0)*100)+'%':'--');
  row('LAUNCH',rwr.launch_warning?`YES ${Math.round((rwr.launch_strength||0)*100)}%`:'NO',rwr.launch_warning?'#fb7185':DDI_TEXT);
  const launchAgeText=rwr.launch_age_s!=null?Number(rwr.launch_age_s).toFixed(1)+'S'+(rwr.launch_warning?'':' MEM'):'--';
  row('BEARING / AGE',`${bearing} / ${launchAgeText}`);
  const own=(frame.missiles1||[]).filter(m=>m.alive&&m.owner_index===selected);
  const ownText=own.length?own.slice(0,2).map(m=>`M${m.missile_id}:${m.datalink_locked?'ILLUM':'BALLISTIC'}`).join('  '):'NONE';
  row('OWN MSL',ownText);
  const ev=eventAt(fi,selected),boxY=py+ph-62;
  ctx.fillStyle='#06140b';ctx.fillRect(px+12,boxY,pw-24,50);ctx.strokeStyle=DDI_GREEN;ctx.strokeRect(px+12,boxY,pw-24,50);
  ctx.fillStyle=DDI_GREEN;ctx.font='bold 9px ui-monospace,monospace';ctx.fillText('SENSOR / OWN-SHIP EVENT',px+20,boxY+15);
  ctx.fillStyle=DDI_TEXT;ctx.font='bold 11px ui-monospace,monospace';ctx.fillText((ev||'—').slice(0,54),px+20,boxY+35);
}

function missilesMap(list){const m={};for(const x of list||[])m[x.missile_id]=x;return m;}
function missileList(frame,u){
  const a=missilesMap(frame.missiles0),b=missilesMap(frame.missiles1),out=[],dt=Math.max(frame.t1-frame.t0,1e-6);
  for(const key of new Set([...Object.keys(a),...Object.keys(b)])){
    let s=a[key],e=b[key];
    if(!s&&!e)continue;
    if(!s){s={...e,position_ned_m:e.position_ned_m.map((v,i)=>v-e.velocity_ned_mps[i]*dt),alive:true};}
    const pos=s.position_ned_m.map((v,i)=>lerp(v,e.position_ned_m[i],u));
    out.push({missile_id:Number(key),owner_index:e.owner_index,target_index:e.target_index,
      pos,alive:!!e.alive,showDeath:!!(s&&s.alive&&!e.alive&&u<.82)});
  }
  return out;
}
function sensorAt(frame,index,u){
  const a=frame.sensors0?.[index],b=frame.sensors1?.[index];
  if(!a||!b)return {track:{},rwr:{}};
  const out=JSON.parse(JSON.stringify(b));
  const ta=a.track||{},tb=b.track||{};
  if(ta.valid&&tb.valid&&ta.position_ned_m&&tb.position_ned_m){
    out.track.position_ned_m=ta.position_ned_m.map((v,i)=>lerp(v,tb.position_ned_m[i],u));
    if(ta.velocity_ned_mps&&tb.velocity_ned_mps)
      out.track.velocity_ned_mps=ta.velocity_ned_mps.map((v,i)=>lerp(v,tb.velocity_ned_mps[i],u));
  }
  return out;
}

// Precompute cockpit-only and global event feeds.
const globalEvents=[],sensorEvents=[];
for(let i=0;i<frames.length;i++){
  const f=frames[i];globalEvents[i]=(f.events||[]).map(e=>e.text).filter(Boolean);
  sensorEvents[i]=[[],[]];
  for(let ai=0;ai<2;ai++){
    const s0=f.sensors0?.[ai]||{},s1=f.sensors1?.[ai]||{},t0=s0.track||{},t1=s1.track||{},r0=s0.rwr||{},r1=s1.rwr||{};
    const arr=[];
    if(!t0.valid&&t1.valid)arr.push('RADAR: TRACK ESTABLISHED');
    if(t0.valid&&!t1.valid)arr.push('RADAR: TRACK LOST');
    if(!r0.launch_warning&&r1.launch_warning)arr.push('RWR: MISSILE LAUNCH WARNING');
    if(r0.lock_warning&&!r1.lock_warning)arr.push('RWR: LOCK LOST');
    for(const e of f.events||[]){
      if(e.actor===ai&&e.type==='launch'){
        arr.push(e.accepted?`OWN LAUNCH: M${e.missile_id}`:`LAUNCH REJECTED: ${String(e.reason||'').toUpperCase()}`);
      } else if(e.actor===ai&&e.type==='countermeasure'&&e.accepted)arr.push('OWN CHAFF RELEASE');
      else if(e.target===ai&&e.type==='hit')arr.push('AIRCRAFT HIT');
      else if(e.actor===ai&&e.type==='hit')arr.push('MISSILE HIT CONFIRMED');
    }
    sensorEvents[i][ai]=[...new Set(arr)];
  }
}

function drawResultBanner(frame){
  if(!frame.terminationReason)return;
  let text=frame.terminationReason.replaceAll('_',' ').toUpperCase(), col=AMBER;
  if(frame.terminationReason==='blue_win'){text=selected===0?'BLUE BVR KILL':'RED DOWN';col=selected===0?GREEN:RED;}
  else if(frame.terminationReason==='blue_shot_down'){text=selected===1?'RED BVR KILL':'BLUE DOWN';col=selected===1?GREEN:RED;}
  ctx.fillStyle='rgba(2,9,15,.9)';ctx.fillRect(24,H-64,420,44);ctx.strokeStyle=col;ctx.lineWidth=2;ctx.strokeRect(24,H-64,420,44);
  ctx.fillStyle=col;ctx.font='bold 16px ui-monospace,monospace';ctx.fillText('RESULT: '+text,40,H-36);
}

function render(){
  const base=locate(time);base.frame=frames[base.i];base.frameIndex=base.i;
  ctx.clearRect(0,0,W,H);
  if(view==='global')drawGlobal(base);
  else if(view==='chase')drawChase(base);
  else drawSensor(base);
  if(time>=DATA.duration-1e-6)drawResultBanner(base.frame);
  timeline.value=time;
  clockEl.textContent=`${fmtTime(time)} / ${fmtTime(DATA.duration)}`;
  const names={global:'GLOBAL · OMNISCIENT DEBUG',chase:'ATTACHED AIRCRAFT CAMERA',sensor:'ONBOARD SENSOR · NO GROUND TRUTH'};
  const option=base.frame.decisionIntent ? ` · ${base.frame.decisionIntent}` : '';
  badge.textContent=`${names[view]} · ${selected===0?'BLUE':'RED'}${option}`;
  if(selected===0)badge.style.borderColor='#38bdf8';else badge.style.borderColor='#fb7185';
  if(view==='sensor')badge.style.borderColor=DDI_GREEN;
}
function tick(ts){
  if(!lastTs)lastTs=ts;
  const dt=Math.min((ts-lastTs)/1000,.1);lastTs=ts;
  if(playing){time+=dt*speed;if(time>=DATA.duration){time=DATA.duration;playing=false;playPauseBtn.textContent='重播';}}
  render();requestAnimationFrame(tick);
}
document.querySelectorAll('[data-view]').forEach(btn=>btn.addEventListener('click',()=>{
  view=btn.dataset.view;document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b===btn));
}));
document.querySelectorAll('[data-aircraft]').forEach(btn=>btn.addEventListener('click',()=>{
  selected=Number(btn.dataset.aircraft);
  document.querySelectorAll('[data-aircraft]').forEach(b=>b.classList.toggle('active',b===btn));
}));
playPauseBtn.addEventListener('click',()=>{
  if(time>=DATA.duration-1e-6)time=0;
  playing=!playing;playPauseBtn.textContent=playing?'暂停':'播放';
});
speedBtn.addEventListener('click',()=>{speed=speed===0.5?1:(speed===1?2:0.5);speedBtn.textContent=speed.toFixed(1)+'×';});
timeline.addEventListener('input',()=>{time=Number(timeline.value);});
window.addEventListener('keydown',e=>{
  if(e.key==='1')document.querySelector('[data-view="global"]').click();
  if(e.key==='2')document.querySelector('[data-view="chase"]').click();
  if(e.key==='3')document.querySelector('[data-view="sensor"]').click();
  if(e.key.toLowerCase()==='q')document.querySelector('[data-aircraft="0"]').click();
  if(e.key.toLowerCase()==='e')document.querySelector('[data-aircraft="1"]').click();
  if(e.code==='Space'){e.preventDefault();playPauseBtn.click();}
});
document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b.dataset.view===view));
document.querySelectorAll('[data-aircraft]').forEach(b=>b.classList.toggle('active',Number(b.dataset.aircraft)===selected));
playPauseBtn.textContent=playing?'暂停':(time>=DATA.duration?'重播':'播放');
render();requestAnimationFrame(tick);
</script>
</body>
</html>
"""
