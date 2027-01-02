#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
//__DEFINES__
#define SDIV 4
#if defined(SPLIT_P1) || defined(TREE_RECORD) || defined(TREE_MESH)
layout(location = 0) out vec4 gOut0;
layout(location = 1) out vec4 gOut1;
layout(location = 2) out vec4 gOut2;
layout(location = 3) out vec4 gOut3;
layout(location = 4) out vec4 gOut4;
layout(location = 5) out vec4 gOut5;
layout(location = 6) out vec4 gOut6;
#elif defined(TINST_PASS)
layout(location = 0) out vec4 iOut0;
layout(location = 1) out vec4 iOut1;
layout(location = 2) out vec4 iOut2;
#else
out vec4 outColor;
#endif
#if defined(SPLIT_P1) || defined(TREE_RECORD)
uniform sampler2D tMeshT;  // the mesh depth pre-pass: radial distance to the nearest opaque mesh along this pixel's ray (1e30: none)
                           // and, where that is a drawn crown, which tree's (TREE_DRAW)
#endif
#ifdef SPLIT_P1
uniform highp usampler2D tStars;   // the night sky's star map (template_b.html skyMap): its cell table, then its star list
uniform mat3 uStarRot;     // world -> the star map's J2000 frame at this hour (template_c.html starFrame)
uniform float uStarLim;    // the faintest magnitude the eye sees at the zenith, from the sun's depression (starLimit)
uniform vec2 uStarMag;     // a star's magnitude from its byte in the map: offset, step
#endif
#ifdef SPLIT_SH
uniform sampler2D tG0; uniform sampler2D tG3; uniform sampler2D tG6;
#endif
#if defined(SPLIT_P3) || defined(SUN_PASS) || (defined(SPLIT_SH) && defined(MESH_TREES))
uniform highp sampler2DArrayShadow tMeshSh;   // mesh casters' sun depth, one layer per footprint (finest last)
uniform mat4 uShM[MESH_SH_LAYERS];            // world -> layer clip space
uniform vec4 uShP[MESH_SH_LAYERS];            // texel size (uv), the tree layer's inner square (|clip|), depth bias (normalised), unused
uniform int uShN;                             // layers rendered: 0 without mesh casters
#endif
#ifdef SPLIT_P3
uniform sampler2D tG0; uniform sampler2D tG1; uniform sampler2D tG2; uniform sampler2D tG3; uniform sampler2D tG4; uniform sampler2D tG5;
uniform sampler2D tSh;
uniform sampler2D tMeshRefl;   // mirrored mesh pass: reflected colour, camera path length to the mirrored point (< 0: none)
uniform int uMeshRefl;
uniform sampler2D tG6;         // where each pixel's sun shadow starts: the mesh casters are looked up from there
#endif

uniform vec2 uRes;
uniform vec2 uJitter;      // sub-pixel offset for temporal upsampling (scene pixels)
uniform float uTime;
uniform vec3 uCamPos;
uniform mat3 uCamRot;
uniform float uTanHalf;
uniform vec3 uSunDir;
uniform vec3 uSunCol;
uniform vec3 uSkyCol;
uniform vec3 uHorCol;
uniform float uDusk;
uniform vec3 uGlow;       // sunset/twilight glow toward the sun's azimuth
uniform float uExposure;
uniform int uQual;
uniform int uDetail;       // 1 full detail, 0 lite (canopy sheet instead of trees, no lake reflections)
uniform int uDbg;
uniform int uCone;         // 1: primary rays start at their 8x8 block's cone distance (tTree rows TREE_N..)

uniform sampler2D tLocH;   // RGB32F bed, water delta, castle base height (the mesh shader's) (2 m, map-aligned)
uniform sampler2D tLocA;   // RGBA8  road, trees, hedge sd, building sd
uniform sampler2D tLocB;   // RGB8   the lake's shingle as a smooth field (made at load in the old wall channel), stream sd,
                           //        surface class (copied in at load over the old far-step bound; read with texelFetch)
uniform sampler2D tMH;     // RG32F  10 m  (+-5 km)
uniform sampler2D tMS;     // sRGB   Sentinel-2 albedo
uniform sampler2D tMF;     // R8     plantation density
uniform sampler2D tAH;     // 30 m (+-12 km)
uniform sampler2D tAS;
uniform sampler2D tAF;
uniform sampler2D tBH;     // 120 m (+-36 km)
uniform sampler2D tBS;
uniform sampler2D tFor;    // RG8    essay Forest-map density, field fraction (8 m)
uniform sampler2D tTree;   // RGBA8  per 7 m tree cell (cells -TREE_G0..): 3D-tree density, conifer fraction, tallest tree within two cells / 25.5 m (rendered at load)
                           //        rows TREE_N..: columns 0..239 per 8x8 pixel block, cone pre-pass baseline march state (each frame):
                           //        float bits of the start t_k with the baseline step index k in the low 9 bits, 0 = no skip;
                           //        columns 240.. float bits of the static max-height grid the cone pass bounds against (at load)

uniform vec3 uLocU; uniform vec3 uLocV; uniform vec2 uLocM;
uniform vec3 uForU; uniform vec3 uForV; uniform vec2 uForM;
uniform vec4 uTw[NTW];     // tower: east, north, radius, top (the shading pass's mesh towers)
uniform vec4 uTx[NTW];     // tower: roof type

// non-constant zero: stops the D3D compiler from unrolling loops (and inlining their bodies N times)
#define ZERO min(uQual, 0)

#define CEIL 1240.0
#define TMAX 46000.0
#define VEGMAX 23.0
#define TREE_FAR 2600.0          // how far the raymarched trees reach (?trees=raymarched)
#ifdef MESH_TREES
// mesh trees (the default; ?trees=raymarched leaves MESH_TREES out): their own pass draws the tree table's trees, so
// the primary march takes vegetation mode 3
// (evalTop) where it took mode 1. Debug bit 1048576 brings the raymarched trees back (mode 1), the within-page A/B's
// other arm. Trees stand in the table's cells (|x|, |z| < 5040 m), so an outside tree's crown (r <= 4.9 m, its centre
// 1.75 m into its cell) comes no nearer than 5036.85 m: within TREE_EDGE the march needs none of them
#define VM_TREES ((uDbg & 1048576) != 0 ? 1 : 3)
#define TREE_EDGE 5036.0
// the lake's mirror pass draws the table's trees too (template_c.html drawReflections): while it does (uTreeRefl), a
// ray reflected off the main lake marches none of them within the table, and the sheet beyond (evalTop;
// trace()'s r is the hit)
uniform int uTreeRefl;
#define VM_REFL (VM_TREES == 3 && uTreeRefl != 0 && abs(r.s.wy - LAKE) < 0.25 ? 3 : 2)
uniform vec3 uTreeKit[24];     // the kit's species colours (linear): bark, upper bark and leaves, species by species; shade()
                               // takes the bark's, the leaves taking the drawn crowns' colours
uniform vec2 uTreeFar;         // a mesh tree's bark turns to the drawn crowns' (shade()) between these distances (m)
// the species' own sun shadows (template_c.html treeShadow): layer uShT of tMeshSh (-1: none) holds the trees the
// camera draws as their species, so the sun's march leaves them out (speciesShade) and the shading pass looks the layer
// up for each pixel (frag5.glsl treeSun). uSpR: the forest's reach and a tree apart's (m, 3D, from the camera); tApart:
// the table's cells by their tree's class (template_b.html treeClasses): 1 where it stands apart, 0.5 where it is a
// screen's, which keeps its drawn crown and so its raymarched shadow
uniform int uShT;
uniform vec2 uSpR;
uniform highp sampler2D tApart;
#else
#define VM_TREES 1
#define VM_REFL 2
#endif
#define PI 3.14159265

// ------------------------------------------------------------------ hashing / noise
float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
vec4 hash42(vec2 p) { vec4 p4 = fract(vec4(p.xyxy) * vec4(0.1031, 0.1030, 0.0973, 0.1099)); p4 += dot(p4, p4.wzxy + 33.33); return fract((p4.xxyz + p4.yzzw) * p4.zywx); }
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p); vec2 u = f * f * (3. - 2. * f);
  float a = hash12(i), b = hash12(i + vec2(1, 0)), c = hash12(i + vec2(0, 1)), d = hash12(i + vec2(1, 1));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
float fbm4(vec2 p) { float s = 0., a = 0.5; for (int i = 0; i < 4; i++) { s += a * vnoise(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p; a *= 0.5; } return s; }

// loch surface ripples; octaves fade out once they fall below the pixel footprint (pix, metres)
float waveH(vec2 xz, float pix) {
  vec2 w = uTime * vec2(0.6, 0.25);
  return 0.5 * vnoise(xz * 0.09 + w * 0.05)
       + 0.3 * vnoise(xz * 0.31 - w * 0.12) * (1. - smoothstep(4., 12., pix))
       + 0.2 * vnoise(xz * 1.05 + w * 0.4) * (1. - smoothstep(1.2, 3.5, pix));
}
vec3 waterNormal(vec2 xz, float t, float pix) {
  float e = 0.25;
  float h0 = waveH(xz, pix), hx = waveH(xz + vec2(e, 0.), pix), hz = waveH(xz + vec2(0., e), pix);
  float s = 0.15 * (1. - smoothstep(150., 2500., t)) + 0.025;
  return normalize(vec3((h0 - hx) / e * s, 1., (h0 - hz) / e * s));
}

float sdBox(vec3 p, vec3 b) { vec3 q = abs(p) - b; return length(max(q, 0.)) + min(max(q.x, max(q.y, q.z)), 0.); }
float sdRBox(vec3 p, vec3 b, float r) { vec3 q = abs(p) - b + r; return length(max(q, 0.)) + min(max(q.x, max(q.y, q.z)), 0.) - r; }
float sdEll(vec3 p, vec3 r) { float k0 = length(p / r); float k1 = length(p / (r * r)); return k0 * (k0 - 1.) / max(k1, 1e-6); }
float sdCone(vec2 w, float R, float h) { return max(dot(w - vec2(R, 0.), normalize(vec2(h, R))), -w.y); }   // w = (radial, height above base)

// ------------------------------------------------------------------ height textures
vec3 texRG(sampler2D s, vec2 uv) {
#ifdef MANUAL_BILERP
  ivec2 sz = textureSize(s, 0);
  vec2 x = uv * vec2(sz) - 0.5; vec2 i = floor(x); vec2 f = x - i;
  ivec2 a = clamp(ivec2(i), ivec2(0), sz - 1), b = clamp(ivec2(i) + 1, ivec2(0), sz - 1);
  vec3 v00 = texelFetch(s, a, 0).rgb, v10 = texelFetch(s, ivec2(b.x, a.y), 0).rgb;
  vec3 v01 = texelFetch(s, ivec2(a.x, b.y), 0).rgb, v11 = texelFetch(s, b, 0).rgb;
  return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
#else
  return textureLod(s, uv, 0.).rgb;
#endif
}
vec2 uvM(vec2 xz) { return (xz + 5005.) / 10010.; }
vec2 uvA(vec2 xz) { return (xz + 12015.) / 24030.; }
vec2 uvB(vec2 xz) { return (xz + 36060.) / 72120.; }

vec2 regionalH(vec2 xz) {
  float m = max(abs(xz.x), abs(xz.y));
  if (m < 4700.) return texRG(tMH, uvM(xz)).xy;
  if (m < 11600.) {
    vec2 a = texRG(tAH, uvA(xz)).xy;
    if (m < 4990.) return mix(texRG(tMH, uvM(xz)).xy, a, smoothstep(4700., 4990., m));
    return a;
  }
  vec2 b = texRG(tBH, uvB(xz)).xy;
  if (m < 11990.) return mix(texRG(tAH, uvA(xz)).xy, b, smoothstep(11600., 11990., m));
  return b;
}

struct GS { float bed; float wd; float lw; float ed; vec2 luv; vec4 la; };

GS sampleGround(vec2 xz) {
  GS g;
  vec2 r = regionalH(xz);
  g.luv = vec2(dot(uLocU, vec3(xz, 1.)), dot(uLocV, vec3(xz, 1.)));
  g.lw = 0.; g.la = vec4(0., 0., 1., 1.);
  vec2 e = min(g.luv, 1. - g.luv) * uLocM;
  float ed = min(e.x, e.y);
  g.ed = ed;
  if (ed > 0.) {
    g.lw = smoothstep(0., 80., ed);
    r = mix(r, texRG(tLocH, g.luv).xy, g.lw);
    g.la = textureLod(tLocA, g.luv, 0.);
  }
  g.bed = r.x; g.wd = r.y;
  return g;
}

// how far along a ray it enters the local layer (its grid's uv square): 1e9 for a ray that starts inside it or never
// enters. The march's steps end there (trace(), and the cone pass's replay of it), so it samples the layer from its edge
float localEntry(vec3 ro, vec3 rd) {
  vec2 o = vec2(dot(uLocU, vec3(ro.xz, 1.)), dot(uLocV, vec3(ro.xz, 1.)));
  vec2 d = vec2(dot(uLocU.xy, rd.xz), dot(uLocV.xy, rd.xz));
  vec2 inv = vec2(d.x < 0. ? -1. : 1., d.y < 0. ? -1. : 1.) / max(abs(d), vec2(1e-12));
  vec2 a = -o * inv, b = (1. - o) * inv;
  float tA = max(min(a.x, b.x), min(a.y, b.y)), tB = min(max(a.x, b.x), max(a.y, b.y));
  return tA > 0. && tA < tB ? tA : 1e9;
}

#ifdef MESH_TREES
// Only used at samples inside the tree table. The first forward exit plane in x or z ends the tree-free ray segment.
float treeTableExit(vec3 ro, vec3 rd) {
  vec2 ends = (TREE_EDGE - sign(rd.xz) * ro.xz) / max(abs(rd.xz), vec2(1e-12));
  return min(ends.x, ends.y);
}
#else
#define treeTableExit(ro, rd) 1e5
#endif

float bldSd(GS g) { return mix(12.7, g.la.w * 25.5 - 12.8, step(0.01, g.lw)); }

// procedural micro-relief on top of the ~30 m Copernicus DEM
float detailH(vec2 xz, GS g, float t) {
  if (t > 3200.) return 0.;
  float amp = mix(1.7, 0.2, g.lw);
  amp *= clamp(-g.wd * 0.3, 0., 1.);
  amp *= (1. - g.la.r * g.lw) * smoothstep(0., 3., bldSd(g));
  float n = (vnoise(xz * 0.043) - 0.5) * amp + (vnoise(xz * 0.161 + 17.) - 0.5) * amp * 0.4;
  if (t < 700.) n += (vnoise(xz * 0.57 + 3.) - 0.5) * amp * 0.15;
  return n * (1. - smoothstep(2200., 3200., t));
}

// ------------------------------------------------------------------ the Forest's path beyond the local layer
// metres from the middle of White Hound's path towards Grawp's clearing (meta.forest_path), where his Forest map carries
// it on past the grounds map, whose paths the local layer draws: that layer's 2 m texels end there, and the Forest
// layer's, 8 m wide, would cut a ride for it. 1e3 or so farther off than FPATH_FAR
#define FPATH_SOFT_M2 3.          // its earth thins as exp(-d2 / this), as the local layer draws the path that leads here
#define FPATH_CLEAR_M 3.5         // no trunk stands nearer its middle, as round the grounds map's
#define FPATH_FAR 12.
const vec2 FPATHS[FPATH_N] = vec2[FPATH_N](FPATH);
float forestPathD(vec2 p) {
  float d2 = 1e6;
  if (any(lessThan(p, FPATH_LO - FPATH_FAR)) || any(greaterThan(p, FPATH_HI + FPATH_FAR))) return 1e3;
  for (int k = ZERO; k < FPATH_N - 1; k++) {
    vec2 q = p - FPATHS[k], b = FPATHS[k + 1] - FPATHS[k];
    q -= b * clamp(dot(q, b) / dot(b, b), 0., 1.);
    d2 = min(d2, dot(q, q));
  }
  return sqrt(d2);
}

// ------------------------------------------------------------------ vegetation
float vegDensity(vec2 xz, GS g, out float conF) {
  conF = 0.12;                                       // essay: mainly deciduous, admixture of conifers
  float d = 0.;
  vec2 fuv = vec2(dot(uForU, vec3(xz, 1.)), dot(uForV, vec3(xz, 1.)));
  vec2 fe = min(fuv, 1. - fuv) * uForM;
  float fw = smoothstep(0., 300., min(fe.x, fe.y));
  if (fw > 0. && g.lw < 1.) d = textureLod(tFor, fuv, 0.).r * fw;
  if (g.lw > 0.) d = mix(d, g.la.g, g.lw);
  float rr = length(xz);
  float sw = smoothstep(2500., 3500., rr);
  if (sw > 0.) {                                     // real conifer plantations (Sentinel-2), outside the essay's core
    float m = max(abs(xz.x), abs(xz.y));
    float s = m < 4950. ? textureLod(tMF, uvM(xz), 0.).r : (m < 11950. ? textureLod(tAF, uvA(xz), 0.).r : 0.);
    s *= sw;
    if (s > d) { conF = mix(conF, 1., smoothstep(0., 0.25, s - d)); d = s; }
  }
  conF = max(conF, 1. - smoothstep(120., 230., length(xz - STATION)));   // pine bank below the station
  conF = max(conF, 0.85 * (1. - smoothstep(260., 480., length(xz - GRAWP))));  // pines round Grawp's clearing
  return d;
}

float vegMask(GS g) { return step(g.wd, -0.9) * (1. - g.la.r * g.lw) * smoothstep(0.5, 2.5, bldSd(g)); }

// density and conifer fraction at a tree's own position, so each tree is the same whichever ray finds it
float treeDens(vec2 xz, out float conF) {
  GS g;
  g.luv = vec2(dot(uLocU, vec3(xz, 1.)), dot(uLocV, vec3(xz, 1.)));
  vec2 e = min(g.luv, 1. - g.luv) * uLocM;
  g.ed = min(e.x, e.y);
  if (g.ed > 80.) {                                  // well inside the local layer only its textures matter
    g.lw = 1.; g.la = textureLod(tLocA, g.luv, 0.); g.wd = texRG(tLocH, g.luv).y; g.bed = 0.;
  } else g = sampleGround(xz);
  return vegDensity(xz, g, conF) * vegMask(g);
}

// height of the tree in a cell with hash h (r: crown radius)
float treeH(vec4 h, float dens, bool con, out float r) {
  float hh = fract(h.w * 13.7);
  float H = (con ? mix(13., 21., hh) : mix(10., 19., hh)) * (0.72 + 0.28 * smoothstep(0.1, 0.8, dens));
  r = con ? H * 0.23 : mix(3.0, 4.9, fract(hh * 7.3));
  return H;
}

// per-tree 3D shapes (crown on a trunk) within TREE_FAR: 7 m jittered cells, 3x3 neighbourhood.
// Returns a distance bound that also covers trees in cells not visited (TREE_SAFE away) and, when a crown or trunk
// is the nearest thing (tp.w > 0), that tree: tc = (centre, crown radius, height), tp = (conifer, crown half-height,
// hue, 1 crown / 2 trunk). mh: tallest tree within two cells (tab: from tTree); trees beyond are >= 10.85 m away.
#define TREE_SAFE 3.85
#if defined(SPLIT_SH) && defined(MESH_TREES)
// whether the sun's march leaves out the tree in table cell cc (centre ctr, height H, the ground gy under the march's
// sample): the camera draws it as its species, nearer than its reach (uSpR) and not a screen's, and its whole crown lies
// within the tree layer's inner square (uShP.y), which holds every tree within reach from anywhere in the camera's cell
bool speciesShade(vec2 cc, vec2 ctr, float gy, float H) {
  float d = distance(vec3(ctr.x, gy, ctr.y), uCamPos);
  if (uShT < 0 || d >= max(uSpR.x, uSpR.y)) return false;
  float k = texelFetch(tApart, ivec2(cc + TREE_G0), 0).r;
  if (abs(k - 0.5) < 0.25 || (d >= uSpR.x && k < 0.75)) return false;
  vec4 c = uShM[uShT] * vec4(ctr.x, gy + 0.5 * H, ctr.y, 1.);
  return max(abs(c.x), abs(c.y)) < uShP[uShT].y;
}
#endif
float treeSD(vec3 p, float gy, float mh, bool tab, out vec4 tc, out vec4 tp) {
  vec2 c0 = floor(p.xz / 7.);
  float best = TREE_SAFE, hy = p.y - gy;
  tc = vec4(0.); tp = vec4(0.);
  if (hy - mh > 1.) return min(hy - mh, 10.85);     // clear above every crown nearby (> 1 m: never a hit)
  for (int k = ZERO; k < 9; k++) {
    int j = (k + 4) % 9;                             // own cell first: tightens the bound sooner
    vec2 cc = c0 + vec2(float(j % 3), float(j / 3)) - 1.;
    vec4 h = hash42(cc);
    vec2 ctr = (cc + 0.25 + 0.5 * h.yz) * 7., q = p.xz - ctr;
    float rq = length(q);
    if (rq - 4.9 > best) continue;                   // no crown from this cell can be nearer
    float conF, dens;
    if (tab) { vec2 v = texelFetch(tTree, ivec2(cc + TREE_G0), 0).rg; dens = v.x; conF = v.y; }
    else dens = treeDens(ctr, conF);
    if (h.x >= dens) continue;
    bool con = h.w < conF;
    float r, H = treeH(h, dens, con, r);
    if (rq - r > best) continue;
#if defined(SPLIT_SH) && defined(MESH_TREES)
    if (tab && speciesShade(cc, ctr, gy, H)) continue;   // the tree layer casts its species' shadow instead
#endif
    float a = con ? 0. : 0.36 * H, dc;
    if (con) dc = sdCone(vec2(rq, hy - 0.12 * H), r, 0.88 * H);
    else dc = sdEll(vec3(q.x, hy - (H - a), q.y), vec3(r, a, r));
    float dt = max(rq - 0.25 - 0.012 * H, max(hy - (con ? 0.5 * H : H - a), -hy - 0.5));
    float dd = min(dc, dt);
    if (dd < best) { best = dd; tc = vec4(ctr, r, H); tp = vec4(con ? 1. : 0., a, h.w, dc <= dt ? 1. : 2.); }
  }
  return best;
}

// far canopy as a smooth sheet (beyond the tree table, or TREE_FAR for the raymarched trees; lite detail; lake reflections)
float canopyTop(vec2 xz, float gy, float dens, float conF, out vec4 tc, out vec4 tp) {
  tc = vec4(0.);
  tp = vec4(conF > 0.5 ? 1. : 0., 0., 0.5, -1.);
  return gy + 14. * smoothstep(0.05, 0.55, dens) * (0.8 + 0.4 * vnoise(xz * 0.08));
}
