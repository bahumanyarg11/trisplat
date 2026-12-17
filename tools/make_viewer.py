"""Write a self-contained HTML 3D viewer (drag to rotate, scroll/pinch to zoom, no internet).

  python tools/make_viewer.py out/fruit_mesh.ply [more.ply ...] --names "Reconstructed" ... --out viewer.html
"""
import argparse
import base64
import json

import numpy as np
import trimesh

HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>html,body{margin:0;height:100%;background:#f4f1ec;font-family:-apple-system,Segoe UI,sans-serif;color:#1B2A4A;overflow:hidden}
canvas{width:100%;height:100%;display:block;cursor:grab;touch-action:none}canvas:active{cursor:grabbing}
#ui{position:absolute;top:14px;left:14px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
button{border:1px solid #1B2A4A33;background:#fff;color:#1B2A4A;border-radius:8px;padding:7px 12px;font-size:14px;cursor:pointer}
button.on{background:#1B2A4A;color:#fff}#info{position:absolute;bottom:14px;left:14px;font-size:13px;opacity:.85;white-space:pre}
#help{position:absolute;bottom:14px;right:14px;font-size:12px;opacity:.6}</style></head><body>
<canvas id="c"></canvas><div id="ui"></div><div id="info"></div><div id="help">drag: rotate · scroll / pinch: zoom · double-click: reset</div>
<script>
const MODELS=__DATA__;
function dec(b64,T){const s=atob(b64),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new T(u.buffer)}
const cv=document.getElementById('c'),gl=cv.getContext('webgl2',{antialias:true});
if(!gl){document.body.innerHTML='<p style="padding:20px">WebGL2 is not available in this browser.</p>'}
const vs=`#version 300 es
in vec3 p;in vec3 n;in vec3 c;uniform mat4 M,P;uniform float ps;out vec3 vn,vc;void main(){vn=mat3(M)*n;vc=c;gl_Position=P*M*vec4(p,1.);gl_PointSize=ps/gl_Position.w;}`;
const fs=`#version 300 es
precision mediump float;in vec3 vn,vc;out vec4 o;void main(){if(length(vn)<0.1){o=vec4(vc,1.);return;}vec3 N=normalize(vn);
float d=max(dot(N,normalize(vec3(.4,.6,.7))),0.)*.75+max(dot(N,normalize(vec3(-.6,-.2,.5))),0.)*.25;
o=vec4(vc*(.38+.72*d),1.);}`;
function sh(t,s){const x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);return x}
const pr=gl.createProgram();gl.attachShader(pr,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pr);gl.useProgram(pr);
const meshes=MODELS.map(m=>{const va=gl.createVertexArray();gl.bindVertexArray(va);
 [['p',dec(m.pos,Float32Array),3,gl.FLOAT,false],['n',dec(m.nrm,Float32Array),3,gl.FLOAT,false],['c',dec(m.col,Uint8Array),3,gl.UNSIGNED_BYTE,true]].forEach(([a,d,k,t,nm])=>{
 const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,d,gl.STATIC_DRAW);const l=gl.getAttribLocation(pr,a);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,k,t,nm,0,0)});
 const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);const idx=dec(m.idx,Uint32Array);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.STATIC_DRAW);
 return {va,count:idx.length,npts:m.npts||0,name:m.name,info:m.info,radius:m.radius}});
let cur=0,yaw=-0.6,pitch=0.45,dist=0,dragging=false,lx=0,ly=0;
const ui=document.getElementById('ui');
meshes.forEach((m,i)=>{const b=document.createElement('button');b.textContent=m.name;b.onclick=()=>{cur=i;upd()};ui.appendChild(b)});
function upd(){[...ui.children].forEach((b,i)=>b.className=i==cur?'on':'');document.getElementById('info').textContent=meshes[cur].info;if(!dist)reset()}
function reset(){dist=meshes[cur].radius*3.2;yaw=-0.6;pitch=0.45}
function mul(a,b){const o=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];o[i*4+j]=s}return o}
function draw(){const w=cv.clientWidth*devicePixelRatio,h=cv.clientHeight*devicePixelRatio;if(cv.width!=w||cv.height!=h){cv.width=w;cv.height=h}
 gl.viewport(0,0,w,h);gl.clearColor(.957,.945,.925,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
 const f=1/Math.tan(0.35),a=w/h,nr=dist*0.05,fr=dist*10;
 const P=new Float32Array([f/a,0,0,0,0,f,0,0,0,0,(fr+nr)/(nr-fr),-1,0,0,2*fr*nr/(nr-fr),0]);
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 const Ry=new Float32Array([cy,0,-sy,0, 0,1,0,0, sy,0,cy,0, 0,0,0,1]);
 const Rx=new Float32Array([1,0,0,0, 0,cp,sp,0, 0,-sp,cp,0, 0,0,0,1]);
 const Zup=new Float32Array([1,0,0,0, 0,0,-1,0, 0,1,0,0, 0,0,0,1]);
 let M=mul(Rx,mul(Ry,Zup));M[14]-=dist;
 gl.uniformMatrix4fv(gl.getUniformLocation(pr,'M'),false,M);gl.uniformMatrix4fv(gl.getUniformLocation(pr,'P'),false,P);
 const m=meshes[cur];gl.bindVertexArray(m.va);gl.uniform1f(gl.getUniformLocation(pr,'ps'),m.radius*0.09*h/900);
 if(m.count)gl.drawElements(gl.TRIANGLES,m.count,gl.UNSIGNED_INT,0);else gl.drawArrays(gl.POINTS,0,m.npts);requestAnimationFrame(draw)}
cv.onpointerdown=e=>{dragging=true;lx=e.clientX;ly=e.clientY;cv.setPointerCapture(e.pointerId)};
cv.onpointerup=()=>dragging=false;
cv.onpointermove=e=>{if(!dragging)return;yaw+=(e.clientX-lx)*0.01;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-ly)*0.01));lx=e.clientX;ly=e.clientY};
cv.onwheel=e=>{e.preventDefault();dist*=Math.exp(e.deltaY*0.0015)};cv.ondblclick=reset;
upd();draw();
</script></body></html>"""


def pack(mesh, name, info):
    v = mesh.vertices - mesh.bounds.mean(0)
    v = (v * 1000).astype(np.float32)                       # metres -> mm
    n = mesh.vertex_normals.astype(np.float32)
    c = mesh.visual.vertex_colors[:, :3].astype(np.uint8)
    b = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    return {"name": name, "info": info, "radius": float(np.linalg.norm(v, axis=1).max()),
            "pos": b(v), "nrm": b(n), "col": b(c), "idx": b(mesh.faces.astype(np.uint32))}


def pack_points(xyz, rgb, name, info):
    """Point cloud (e.g. Gaussian centres) instead of a mesh; xyz in metres, rgb 0..1."""
    v = ((xyz - xyz.mean(0)) * 1000).astype(np.float32)
    b = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    return {"name": name, "info": info, "radius": float(np.linalg.norm(v, axis=1).max()), "npts": len(v),
            "pos": b(v), "nrm": b(np.zeros_like(v)), "col": b((np.clip(rgb, 0, 1) * 255).astype(np.uint8)),
            "idx": b(np.zeros(0, np.uint32))}


def write_viewer(models, path, title="3D fruit viewer"):
    """models: list of (trimesh.Trimesh, name, info_text)."""
    data = [m if isinstance(m, dict) else pack(m, n, i) for m, n, i in models]
    with open(path, "w") as f:
        f.write(HTML.replace("__TITLE__", title).replace("__DATA__", json.dumps(data)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes", nargs="+")
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--out", default="viewer.html")
    a = ap.parse_args()
    names = a.names or [p.split("/")[-1] for p in a.meshes]
    write_viewer([(trimesh.load(p, process=False), n, "") for p, n in zip(a.meshes, names)], a.out)
    print("wrote", a.out)
