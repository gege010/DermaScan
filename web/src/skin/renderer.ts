/**
 * Draws skin procedurally: a soft globe with fine grain, pigment and relief, lit
 * like a product in a white studio. One hidden WebGL canvas serves every picture on the site, so
 * there are no photos of real patients and no image downloads.
 */
export type Feature = { x: number; y: number; r: number; type: FeatureType };
export const FEATURES = {
  mole: 1,
  papule: 2,
  dry: 3,
  dark: 4,
  pale: 5,
  rash: 6,
  ring: 7,
  freckles: 8,
  pit: 9,
  blister: 10,
  wound: 11,
  nail: 12,
  streak: 13,
} as const;
export type FeatureType = keyof typeof FEATURES;
export type Scene = {
  /** Pixels per grain cell, before device scaling. */
  scale: number;
  features: Feature[];
  lens?: { x: number; y: number; r: number; zoom: number };
  seed?: number;
  /** The curved surface in canvas pixels. Everything outside it stays transparent. */
  globe: { x: number; y: number; r: number };
};
// The shader unrolls this loop, so every extra slot slows the first visit.
const MAX = 5;

const FRAGMENT = `
precision highp float;
uniform vec2 uRes; uniform vec3 uTone; uniform float uScale; uniform float uSeed;
uniform vec3 uGlobe; uniform vec4 uLens; uniform vec4 uF[${MAX}]; uniform int uCount;
vec2 hash2(vec2 p){p=vec2(dot(p,vec2(127.1,311.7)),dot(p,vec2(269.5,183.3)));return fract(sin(p+uSeed)*43758.5453);}
float hash(vec2 p){return hash2(p).x;}
float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float v=0.,a=.5;for(int i=0;i<4;i++){v+=a*noise(p);p=p*2.03+7.1;a*=.5;}return v;}
vec3 cells(vec2 p){vec2 n=floor(p),f=fract(p);float a=9.,b=9.;float id=0.;
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){vec2 g=vec2(i,j);vec2 o=hash2(n+g)*.86+.07;
    float d=length(g+o-f);if(d<a){b=a;a=d;id=hash(n+g+3.7);}else if(d<b)b=d;}
  return vec3(a,b-a,id);}
float nail(vec4 f,vec2 p){vec2 d=abs((p-f.xy)/f.z)/vec2(.70,.95);return pow(d.x*d.x*d.x+d.y*d.y*d.y,1./3.);}
vec2 warp(vec2 p){vec2 q=vec2(noise(p*.16),noise(p*.16+19.))-.5;p+=q*2.6;return vec2(p.x*.92+p.y*.16,p.y*1.14);}
// How ragged the outline of each feature type is.
float ragged(float t){return t==1.?.45:t==2.?.25:t==3.?.8:t==4.?.95:t==5.?.85:t==6.?.8:t==7.?.22:t==9.?.3:t==10.?.2:.55;}
float inside(vec4 f,vec2 p){vec2 v=(p-f.xy)/f.z;float a=length(v)+(fbm(v*1.6+f.x*3.)-.47)*ragged(f.w);return a;}
float height(vec2 p){
  vec2 q=warp(p);vec3 a=cells(q);vec3 b=cells(q*2.35+4.);
  float h=.34*smoothstep(0.,.55,a.y)+.22*smoothstep(0.,.6,b.y)+.30*fbm(p*1.7);
  for(int i=0;i<${MAX};i++){if(i>=uCount)break;vec4 f=uF[i];float d=inside(f,p);
    if(f.w==2.){h=mix(h,.55+h*.25,smoothstep(1.2,.5,d));h+=2.1*pow(max(0.,1.-d*d),1.3);}
    if(f.w==10.){float m=smoothstep(1.05,.75,d);h=mix(h,.5,m)+m*3.0*sqrt(max(0.,1.-d*d));}
    if(f.w==1.){h+=.55*smoothstep(1.,.35,d);}
    if(f.w==3.){float m=smoothstep(1.1,.6,d);vec3 c=cells(q*.62+2.);h+=m*(1.15*smoothstep(0.,.16,c.y)-1.1+.5*c.z);}
    if(f.w==7.){h+=.8*exp(-pow((d-.82)*6.,2.));}
    if(f.w==6.){h+=.45*smoothstep(1.1,.6,d)*fbm(p*1.3);}
    if(f.w==11.){h+=1.1*exp(-pow((d-1.)*5.,2.));h=mix(h,.2+1.5*fbm(p*2.6),smoothstep(1.,.7,d));}
    if(f.w==12.){float k=nail(f,p);vec2 v=(p-f.xy)/f.z;h+=.9*smoothstep(1.35,1.05,k);h=mix(h,2.6-2.2*v.x*v.x+.05*sin(v.x*46.),smoothstep(1.02,.98,k));}
    if(f.w==9.){h-=1.5*smoothstep(1.,.3,d);}
  }
  return h;}
vec2 unroll(vec2 d){float r=length(d);return r<.001?d:d*asin(min(r,.9995))/r;}
void main(){
  vec2 px=vec2(gl_FragCoord.x,uRes.y-gl_FragCoord.y);
  vec2 g=(px-uGlobe.xy)/uGlobe.z;float gr=length(g);
  float edge=1.-smoothstep(1.-1.6/uGlobe.z,1.,gr);
  if(edge<=0.){gl_FragColor=vec4(0.);return;}
  float gz=sqrt(max(0.,1.-gr*gr));
  float r=uLens.z>0.?length(px-uLens.xy)/uLens.z:9.;
  float in_=step(r,1.);
  vec2 s=uGlobe.xy+unroll(g)*uGlobe.z;
  if(in_>.5)s=uGlobe.xy+unroll((uLens.xy-uGlobe.xy)/uGlobe.z)*uGlobe.z+(px-uLens.xy)/(uLens.w*(1.-.10*r*r));
  vec2 p=s/uScale;
  float e=in_>.5?.035:.09;
  float t[3];
  // One call in a loop compiles far faster than three written out.
  for(int i=0;i<3;i++)t[i]=height(p+(i==1?vec2(e,0.):i==2?vec2(0.,e):vec2(0.)));
  float h=t[0],hx=t[1],hy=t[2];
  vec2 bump=vec2(h-hx,h-hy)/e;
  vec3 n=normalize(vec3(bump,in_>.5?9.:11.));
  float lum=dot(uTone,vec3(.3,.59,.11));
  float mel=1.-lum;
  vec3 dark=uTone*vec3(.50,.40,.37);
  vec3 blood=mix(vec3(.80,.24,.24),vec3(.43,.07,.15),mel);
  vec3 c=uTone;
  c=mix(c,dark,.16*(fbm(p*.22)-.42));
  c=mix(c,uTone*vec3(1.10,1.0,.96),.35*fbm(p*.2+9.));
  c=mix(c,dark,.10*(1.-smoothstep(0.,.7,h)));
  vec3 cell=cells(warp(p));
  float pore=step(.86,cell.z)*smoothstep(.15,.04,cell.x);
  c=mix(c,dark*.8,pore*(in_>.5?.4:.10));
  float vessel=smoothstep(.045,.0,abs(fbm(p*.75+31.)-.5))*smoothstep(.46,.62,fbm(p*.3+3.));
  if(in_>.5)c=mix(c,blood,vessel*.38*(1.-mel*.55));
  for(int i=0;i<${MAX};i++){if(i>=uCount)break;vec4 f=uF[i];float d=inside(f,p);
    if(f.w==1.){float m=smoothstep(1.02,.80,d);
      vec3 br=mix(vec3(.30,.16,.11),vec3(.10,.055,.045),smoothstep(.35,.85,mel));
      float net=smoothstep(.20,.0,cells(p*3.1+3.).y);
      vec3 body=mix(mix(c,br,.72),br*.62,in_>.5?net*.42:.25*net+.35*fbm(p*2.));
      body=mix(body,br*.5,.6*smoothstep(.62,.05,d));
      c=mix(c,body,m);}
    if(f.w==2.){c=mix(c,mix(uTone,blood,mix(.58,.95,mel)),smoothstep(1.75,.4,d)*.62);
      c=mix(c,mix(vec3(.97,.90,.72),uTone,mel*.5),smoothstep(.34,.12,d)*.75);}
    if(f.w==10.){c=mix(c,mix(uTone,blood,.45),smoothstep(1.7,.9,d)*.55);
      c=mix(c,mix(uTone,vec3(.98,.88,.74),.45),smoothstep(1.,.7,d)*.6);}
    if(f.w==3.){float m=smoothstep(1.1,.55,d);vec3 k=cells(warp(p)*.62+2.);
      c=mix(c,mix(uTone,vec3(.93,.90,.88),.52),m*smoothstep(.02,.22,k.y)*(.35+.65*k.z));
      c=mix(c,mix(dark,blood,.35),m*smoothstep(.10,.0,k.y)*.38);}
    if(f.w==4.){float m=smoothstep(1.15,.45,d);c=mix(c,dark*vec3(.98,.88,.88),m*.72);}
    if(f.w==5.){float m=smoothstep(1.02,.90,d);c=mix(c,mix(uTone,vec3(.98,.90,.85),.84),m);}
    if(f.w==6.){c=mix(c,mix(uTone,blood,mix(.60,.95,mel)),smoothstep(1.2,.3,d)*(.45+.55*fbm(p*1.1)));}
    if(f.w==7.){c=mix(c,mix(uTone,blood,mix(.66,.95,mel)),exp(-pow((d-.82)*4.6,2.))*.85+.16*smoothstep(.9,.5,d));}
    if(f.w==8.){float m=smoothstep(1.1,.7,length((p-f.xy)/f.z));vec3 k=cells(p*.52+11.);
      c=mix(c,mix(uTone,dark,.92),m*step(.42,k.z)*smoothstep(.10+.24*k.z,.05,k.x+.10*fbm(p*2.)));}
    if(f.w==11.){c=mix(c,mix(uTone,blood,.55),smoothstep(1.9,.9,d)*.6);
      vec3 crust=mix(vec3(.50,.17,.12),vec3(.74,.47,.24),smoothstep(.42,.62,fbm(p*1.9)));c=mix(c,crust*mix(1.,.62,mel),smoothstep(1.,.8,d)*.92);}
    if(f.w==12.){float k=nail(f,p);vec2 v=(p-f.xy)/f.z;vec3 plate=mix(uTone,vec3(.97,.79,.75),.72);
      plate=mix(plate,vec3(.98,.93,.89),smoothstep(-.66,-.70,v.y)*.85);plate=mix(plate,vec3(.99,.91,.88),smoothstep(.52,.44,length((v-vec2(0.,1.05))*vec2(1.,1.1)))*.7);
      c=mix(c,dark,smoothstep(1.16,1.0,k)*.55);c=mix(c,plate,smoothstep(1.015,.985,k));}
    if(f.w==13.){float k=nail(f,p);vec2 v=(p-f.xy)/f.z;
      c=mix(c,vec3(.20,.11,.08),smoothstep(.13,.08,abs(v.x-.14-.02*sin(v.y*7.)))*smoothstep(1.,.96,k)*.85);}
    if(f.w==9.){c=mix(c,dark,smoothstep(1.,.4,d)*.5);}
  }
  vec3 key=normalize(vec3(-.42,-.62,.72));
  vec3 round_=in_>.5?vec3(0.,0.,1.):vec3(g,gz);
  vec3 nn=normalize(round_+vec3(bump/11.,0.)*(in_>.5?1.2:.8));
  float wrap=clamp(dot(nn,key)*.62+.38,0.,1.);
  vec3 shadow=uTone*uTone*vec3(.86,.62,.60)+vec3(.02,.008,.012);
  vec3 lit=c*1.05+vec3(.045,.04,.04);
  // Light travels through skin, so its shadows turn warm instead of grey.
  vec3 deep=c*mix(vec3(.62,.42,.38),vec3(.5),mel*.4);
  c=mix(deep,lit,smoothstep(.02,.92,wrap));
  if(in_<.5){
    c=mix(c,shadow,.35*smoothstep(.45,.0,wrap));
    c+=vec3(1.,.93,.90)*pow(1.-gz,4.)*.20*(.4+.6*lum);
  }
  float spec=pow(max(0.,dot(normalize(round_+vec3(bump/11.,0.)*.35),normalize(key+vec3(0.,0.,1.)))),in_>.5?60.:22.);
  c+=vec3(1.,.96,.93)*spec*(in_>.5?.05:.17);
  if(in_>.5){c*=1.06-.30*pow(r,6.);}
  c=clamp(c,0.,1.);
  gl_FragColor=vec4(c*edge,edge);
}`;

type Engine = {
  canvas: HTMLCanvasElement;
  gl: WebGLRenderingContext;
  /** WebGL emulated on the CPU, as on machines without a usable GPU. */
  slow: boolean;
  at: (name: string) => WebGLUniformLocation | null;
};
let engine: Engine | null | undefined;
/**
 * Milliseconds for a small test draw. Browsers do not reliably say when WebGL runs on the CPU:
 * there it takes 10 ms or more, on integrated graphics about 1 ms.
 */
function probe(canvas: HTMLCanvasElement, gl: WebGLRenderingContext, at: Engine['at']) {
  canvas.width = canvas.height = 160;
  gl.viewport(0, 0, 160, 160);
  gl.uniform2f(at('uRes'), 160, 160);
  gl.uniform1f(at('uScale'), 15);
  gl.uniform3f(at('uGlobe'), 80, 80, 120);
  let best = Infinity;
  // The first draw also compiles the shader, so it does not count.
  for (let i = 0; i < 3; i++) {
    const from = performance.now();
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    if (i) best = Math.min(best, performance.now() - from);
  }
  return best;
}
const listeners = new Set<() => void>();
let starting = false;
/** Runs `redraw` whenever the shader becomes ready, which can take seconds on a first visit. */
export function onSkinReady(redraw: () => void) {
  listeners.add(redraw);
  return () => void listeners.delete(redraw);
}
function settle(result: Engine | null) {
  engine = result;
  starting = false;
  if (result) listeners.forEach((redraw) => redraw());
}
/** Compiles off the main thread where the browser allows it, so the page stays usable. */
function start() {
  starting = true;
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl', { antialias: false, preserveDrawingBuffer: true });
  if (!gl) return settle(null);
  const program = gl.createProgram();
  for (const [type, source] of [
    [gl.VERTEX_SHADER, 'attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}'],
    [gl.FRAGMENT_SHADER, FRAGMENT],
  ] as const) {
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  const parallel = gl.getExtension('KHR_parallel_shader_compile');
  const check = () => {
    // Any other question about the program would wait for the compiler.
    if (parallel && !gl.isContextLost()) {
      if (!gl.getProgramParameter(program, parallel.COMPLETION_STATUS_KHR))
        return void setTimeout(check, 50);
    }
    settle(finish(canvas, gl, program));
  };
  setTimeout(check);
}
function finish(canvas: HTMLCanvasElement, gl: WebGLRenderingContext, program: WebGLProgram) {
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.bindAttribLocation(program, 0, 'a');
  gl.vertexAttribPointer(gl.getAttribLocation(program, 'a'), 2, gl.FLOAT, false, 0, 0);
  canvas.addEventListener('webglcontextlost', () => (engine = undefined));
  const at = (name: string) => gl.getUniformLocation(program, name);
  return { canvas, gl, at, slow: probe(canvas, gl, at) > 6 };
}

/** Returns false while the shader compiles or without WebGL; a plain globe drawn in CSS stays visible. */
export function drawSkin(target: HTMLCanvasElement, tone: string, scene: Scene): boolean {
  if (engine === undefined && !starting) start();
  const width = target.clientWidth;
  const height = target.clientHeight;
  if (!engine || !width || !height) return false;
  const { canvas, gl, at, slow } = engine;
  const ratio = slow ? 0.4 : Math.min(window.devicePixelRatio || 1, 1.5);
  const w = Math.round(width * ratio);
  const h = Math.round(height * ratio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  gl.viewport(0, 0, w, h);
  const rgb = [1, 3, 5].map((i) => parseInt(tone.slice(i, i + 2), 16) / 255);
  const lens = scene.lens;
  gl.uniform2f(at('uRes'), w, h);
  gl.uniform3f(at('uTone'), rgb[0], rgb[1], rgb[2]);
  gl.uniform1f(at('uScale'), scene.scale * ratio);
  gl.uniform1f(at('uSeed'), scene.seed ?? 0);
  const { globe } = scene;
  gl.uniform3f(at('uGlobe'), globe.x * ratio, globe.y * ratio, globe.r * ratio);
  gl.uniform4f(
    at('uLens'),
    (lens?.x ?? 0) * ratio,
    (lens?.y ?? 0) * ratio,
    (lens?.r ?? 0) * ratio,
    lens?.zoom ?? 1,
  );
  const packed = new Float32Array(MAX * 4);
  scene.features.slice(0, MAX).forEach((f, i) => {
    // Features are placed on screen; the shader needs their place on the curved surface.
    const [dx, dy] = [(f.x - globe.x) / globe.r, (f.y - globe.y) / globe.r];
    const d = Math.hypot(dx, dy);
    const k = d > 0.001 ? Math.asin(Math.min(d, 0.9995)) / d : 1;
    const x = globe.x + dx * k * globe.r;
    const y = globe.y + dy * k * globe.r;
    packed.set([x / scene.scale, y / scene.scale, f.r / scene.scale, FEATURES[f.type]], i * 4);
  });
  gl.uniform4fv(at('uF[0]'), packed);
  gl.uniform1i(at('uCount'), Math.min(MAX, scene.features.length));
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  if (target.width !== w || target.height !== h) {
    target.width = w;
    target.height = h;
  }
  const paint = target.getContext('2d');
  paint?.clearRect(0, 0, w, h);
  paint?.drawImage(canvas, 0, 0);
  target.dataset.ready = '';
  return true;
}

const waiting = new Set<() => void>();
const watched = new Set<() => void>();
function drain() {
  const [draw] = waiting;
  if (!draw) return;
  waiting.delete(draw);
  draw();
  if (waiting.size) setTimeout(drain);
}
window.addEventListener('beforeprint', () => watched.forEach((draw) => draw()));

/**
 * Calls `draw` when the canvas is near the screen and again when its size changes.
 * Canvases take turns, so a page full of skin never blocks a tap.
 */
export function whenSeen(canvas: HTMLCanvasElement, draw: () => void) {
  let near = false;
  let stale = true;
  const ask = () => {
    if (!near || !stale) return;
    if (!waiting.size) setTimeout(drain);
    waiting.add(run);
  };
  const run = () => {
    stale = false;
    draw();
  };
  const redraw = () => {
    stale = true;
    ask();
  };
  const size = new ResizeObserver(redraw);
  const forget = onSkinReady(redraw);
  const view = new IntersectionObserver(
    (entries) => {
      near = entries[entries.length - 1].isIntersecting;
      if (near) ask();
      else waiting.delete(run);
    },
    { rootMargin: '300px' },
  );
  size.observe(canvas);
  view.observe(canvas);
  watched.add(run);
  return () => {
    forget();
    size.disconnect();
    view.disconnect();
    waiting.delete(run);
    watched.delete(run);
  };
}
