// Interactive viewer for U-MVP's Gaussian centres (plain WebGL, no libraries; adapted from the
// rethinking-asymmetry project page). Clouds live in assets/pts/<scene>_<views>.js and are loaded on demand
// through a <script> tag, so the page also works from file://. Input cameras are drawn as frusta.
(function () {
  var root = document.getElementById("pts"); if (!root) return;
  var FOCAL = 1.25;                                   // focal / (half width)
  var SCN = JSON.parse(root.getAttribute("data-scenes"));
  var st8 = { scene: SCN[0].id, views: 32 };

  function css(name, el) {
    var v = getComputedStyle(el || document.documentElement).getPropertyValue(name).trim();
    var m = v.match(/^#([0-9a-f]{6})$/i); if (!m) return [1, 0.5, 0.75];
    var n = parseInt(m[1], 16); return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255];
  }
  function load(key, cb) {
    if (window.UMVP_PTS && window.UMVP_PTS[key]) return cb(window.UMVP_PTS[key]);
    var s = document.createElement("script"); s.src = "assets/pts/" + key + ".js";
    s.onload = function () { cb(window.UMVP_PTS && window.UMVP_PTS[key]); };
    s.onerror = function () { cb(null); };
    document.head.appendChild(s);
  }
  function b64(str, Type) {
    var bin = atob(str), n = bin.length, u8 = new Uint8Array(n);
    for (var i = 0; i < n; i++) u8[i] = bin.charCodeAt(i);
    return new Type(u8.buffer);
  }
  var sub = function (a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; };
  var add = function (a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; };
  var mul = function (a, s) { return [a[0] * s, a[1] * s, a[2] * s]; };
  var dot = function (a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  var cross = function (a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; };
  var norm = function (a) { var l = Math.sqrt(dot(a, a)) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

  var canvas = root.querySelector("canvas"), hint = root.querySelector(".pts-hint"), strip = root.querySelector(".pts-strip");
  var info = root.querySelector(".pts-info");
  var gl = canvas.getContext("webgl", { antialias: true }) || canvas.getContext("experimental-webgl");
  if (!gl) { hint.textContent = "WebGL is not available in this browser."; return; }
  function compile(vs, fs) {
    function sh(t, src) { var s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw gl.getShaderInfoLog(s); return s; }
    var p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p); return p;
  }
  // camera: OpenCV convention (x right, y down, z forward)
  var CAM = "uniform vec3 uEye, uX, uY, uZ; uniform vec2 uF; uniform vec2 uNF;\n" +
    "vec4 proj(vec3 P) { vec3 d = P - uEye; vec3 c = vec3(dot(d, uX), dot(d, uY), dot(d, uZ));\n" +
    "  float A = (uNF.y + uNF.x) / (uNF.y - uNF.x), B = 2.0 * uNF.x * uNF.y / (uNF.y - uNF.x);\n" +
    "  return vec4(uF.x * c.x, -uF.y * c.y, A * c.z - B, c.z); }\n";
  var pp = compile("attribute vec3 aQ; attribute vec3 aC; uniform vec3 uLo, uSc; uniform float uSize; varying vec3 vC;\n" + CAM +
    "void main() { vec4 p = proj(uLo + aQ * uSc); gl_Position = p; gl_PointSize = clamp(uSize / max(p.w, 1e-4), 1.0, 9.0); vC = aC; }",
    "precision mediump float; varying vec3 vC; void main() { gl_FragColor = vec4(vC, 1.0); }");
  var lp = compile("attribute vec3 aP; " + CAM + "void main() { gl_Position = proj(aP); }",
    "precision mediump float; uniform vec3 uCol; void main() { gl_FragColor = vec4(uCol, 1.0); }");
  var qb = gl.createBuffer(), cb = gl.createBuffer(), fb = gl.createBuffer();
  var D = null, nFr = 0, cam = {}, W = 1, H = 1, raf = 0, idle = true, t0 = 0, fwd, up, side;

  function setData(d) {
    D = d;
    gl.bindBuffer(gl.ARRAY_BUFFER, qb); gl.bufferData(gl.ARRAY_BUFFER, b64(D.pos, Uint16Array), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, cb); gl.bufferData(gl.ARRAY_BUFFER, b64(D.col, Uint8Array), gl.STATIC_DRAW);
    var fr = [], s = D.extent * 0.07, hw = s * 0.5, hh = hw * 544 / 960;
    D.cams.forEach(function (T) {
      var R = function (v) { return [0, 1, 2].map(function (r) { return T[r][0] * v[0] + T[r][1] * v[1] + T[r][2] * v[2] + T[r][3]; }); };
      var q = [[0, 0, 0], [hw, hh, s], [hw, -hh, s], [-hw, -hh, s], [-hw, hh, s]].map(R);
      [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]].forEach(function (e) { fr.push.apply(fr, q[e[0]].concat(q[e[1]])); });
    });
    nFr = fr.length / 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, fb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(fr), gl.STATIC_DRAW);
    fwd = D.fwd; up = D.up; side = cross(fwd, up);
    strip.innerHTML = ""; var im = new Image(); im.src = D.sheet; im.alt = D.cams.length + " input views"; strip.appendChild(im);
    info.textContent = D.n.toLocaleString() + " of " + D.kept.toLocaleString() + " filtered Gaussian centres shown · " + D.cams.length + " input views";
  }
  function fitDist() { return D.radius * FOCAL * Math.max(1, W / H) * 0.95; }
  function reset() { cam = { az: 0, el: 14 * Math.PI / 180, dist: fitDist(), target: D.center.slice() }; idle = true; t0 = performance.now(); draw(); }
  function eyeFrame() {
    var ce = Math.cos(cam.el);
    var back = add(add(mul(fwd, -Math.cos(cam.az) * ce), mul(side, Math.sin(cam.az) * ce)), mul(up, Math.sin(cam.el)));
    var eye = add(cam.target, mul(back, cam.dist));
    var z = norm(sub(cam.target, eye)), x = norm(cross(z, up)), y = cross(z, x);
    return { eye: eye, x: x, y: y, z: z };
  }
  function setCam(p, F) {
    gl.uniform3fv(gl.getUniformLocation(p, "uEye"), F.eye); gl.uniform3fv(gl.getUniformLocation(p, "uX"), F.x);
    gl.uniform3fv(gl.getUniformLocation(p, "uY"), F.y); gl.uniform3fv(gl.getUniformLocation(p, "uZ"), F.z);
    gl.uniform2f(gl.getUniformLocation(p, "uF"), FOCAL, FOCAL * W / H);
    gl.uniform2f(gl.getUniformLocation(p, "uNF"), cam.dist * 0.01, cam.dist * 20 + D.radius * 10);
  }
  function resize() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = Math.max(1, canvas.clientWidth); H = Math.max(1, canvas.clientHeight);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  function visible() { var r = canvas.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; }
  function draw() {
    if (raf || !D) return;
    raf = requestAnimationFrame(function () {
      raf = 0;
      if (canvas.clientWidth !== W || canvas.clientHeight !== H) resize();
      if (idle) {   // gentle sweep until the first interaction
        var u = (performance.now() - t0) / 9000;
        cam.az = 0.4 * Math.sin(2 * Math.PI * u);
        cam.el = (14 + 8 * Math.pow(Math.sin(Math.PI * u), 2)) * Math.PI / 180;
      }
      var F = eyeFrame(), bg = css("--pts-bg", canvas);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(bg[0], bg[1], bg[2], 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.useProgram(pp); setCam(pp, F);
      gl.uniform3fv(gl.getUniformLocation(pp, "uLo"), D.lo); gl.uniform3fv(gl.getUniformLocation(pp, "uSc"), D.sc);
      gl.uniform1f(gl.getUniformLocation(pp, "uSize"), 1.8 * (canvas.width / 1280 + 0.5) * fitDist());
      var aQ = gl.getAttribLocation(pp, "aQ"), aC = gl.getAttribLocation(pp, "aC");
      gl.bindBuffer(gl.ARRAY_BUFFER, qb); gl.enableVertexAttribArray(aQ); gl.vertexAttribPointer(aQ, 3, gl.UNSIGNED_SHORT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, cb); gl.enableVertexAttribArray(aC); gl.vertexAttribPointer(aC, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.drawArrays(gl.POINTS, 0, D.n);
      gl.disableVertexAttribArray(aC);
      gl.useProgram(lp); setCam(lp, F);
      var aP = gl.getAttribLocation(lp, "aP"); gl.enableVertexAttribArray(aP);
      gl.bindBuffer(gl.ARRAY_BUFFER, fb); gl.vertexAttribPointer(aP, 3, gl.FLOAT, false, 0, 0);
      gl.uniform3fv(gl.getUniformLocation(lp, "uCol"), css("--accent")); gl.drawArrays(gl.LINES, 0, nFr);
      gl.disableVertexAttribArray(aP);
      if (idle && visible()) draw();
    });
  }
  function stopIdle() { idle = false; hint.classList.add("fade"); }

  // pointer: left-drag rotate, right / shift / two-finger drag pan, wheel / pinch zoom
  var ptrs = {}, last = null, pinch = 0;
  canvas.addEventListener("contextmenu", function (e) { e.preventDefault(); });
  canvas.addEventListener("pointerdown", function (e) {
    canvas.setPointerCapture(e.pointerId); ptrs[e.pointerId] = [e.clientX, e.clientY];
    last = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; pinch = 0; stopIdle();
  });
  canvas.addEventListener("pointermove", function (e) {
    if (!ptrs[e.pointerId] || !D) return;
    ptrs[e.pointerId] = [e.clientX, e.clientY];
    var ids = Object.keys(ptrs);
    if (ids.length === 2) {
      var a = ptrs[ids[0]], b = ptrs[ids[1]], dd = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (pinch) cam.dist = Math.max(D.radius * 0.05, cam.dist * pinch / dd);
      pinch = dd;
      var mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
      if (last && last.two) panBy(mx - last.x, my - last.y);
      last = { x: mx, y: my, two: true }; draw(); return;
    }
    if (!last || last.two) { last = { x: e.clientX, y: e.clientY, pan: e.shiftKey }; return; }
    var dx = e.clientX - last.x, dy = e.clientY - last.y; last.x = e.clientX; last.y = e.clientY;
    if (last.pan) panBy(dx, dy);
    else { cam.az -= dx * 0.008; cam.el = Math.max(-1.45, Math.min(1.45, cam.el + dy * 0.008)); }
    draw();
  });
  function up_(e) { delete ptrs[e.pointerId]; last = null; pinch = 0; }
  canvas.addEventListener("pointerup", up_); canvas.addEventListener("pointercancel", up_);
  function panBy(dx, dy) {
    var F = eyeFrame(), k = cam.dist / (FOCAL * W / 2);
    cam.target = add(cam.target, add(mul(F.x, -dx * k), mul(F.y, -dy * k)));
  }
  canvas.addEventListener("wheel", function (e) {
    if (!D) return;
    e.preventDefault(); stopIdle();
    cam.dist = Math.max(D.radius * 0.05, cam.dist * Math.exp(e.deltaY * (e.deltaMode ? 0.05 : 0.0015))); draw();
  }, { passive: false });
  if ("ResizeObserver" in window) new ResizeObserver(function () { draw(); }).observe(canvas);
  if ("IntersectionObserver" in window) new IntersectionObserver(function () { draw(); }).observe(canvas);

  // controls
  var segV = root.querySelector("#pts-views"), sel = root.querySelector("#pts-scene"), busy = root.querySelector(".pts-busy");
  SCN.forEach(function (s) { var o = document.createElement("option"); o.value = s.id; o.textContent = s.name; sel.appendChild(o); });
  function show() {
    segV.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", String(Number(b.dataset.v) === st8.views)); });
    var key = st8.scene + "_" + st8.views, keepCam = D && D.__scene === st8.scene;
    busy.hidden = false;
    load(key, function (d) {
      busy.hidden = true;
      if (!d) { info.textContent = "Could not load this point cloud."; return; }
      if (st8.scene + "_" + st8.views !== key) return;   // a newer choice is loading
      d.__scene = st8.scene; resize(); setData(d);
      if (keepCam) draw(); else reset();                  // same scene, other view count: keep the viewpoint
    });
  }
  segV.querySelectorAll("button").forEach(function (b) { b.addEventListener("click", function () { st8.views = Number(b.dataset.v); show(); }); });
  sel.addEventListener("change", function () { st8.scene = sel.value; show(); });
  root.querySelector("#pts-reset").addEventListener("click", function () { if (D) reset(); });
  // load the first cloud only when the section comes near the viewport
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (es) { if (es[0].isIntersecting) { io.disconnect(); show(); } }, { rootMargin: "400px" });
    io.observe(root);
  } else show();
})();
