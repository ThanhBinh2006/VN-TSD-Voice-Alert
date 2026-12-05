/* TSD Voice Alert: HTML5 <video> 30/60 FPS + <canvas> nội suy 60 FPS + Giọng nói zero-lag.
   Thay thế luồng /stream MJPEG & polling cũ bằng SSE (/events) cho 2-thread backend. */
"use strict";

const $ = (id) => document.getElementById(id);
const setHidden = (id, v) => { const n = $(id); if (n) n.hidden = v; };
const setText = (id, v) => { const n = $(id); if (n) n.textContent = v; };
const on = (id, ev, fn) => $(id)?.addEventListener(ev, fn);
const SVG_NS = "http://www.w3.org/2000/svg";
const MODEL_LABEL = { yolo: "YOLO26m" };
const POSITION_LABEL = { left: "Bên trái", front: "Phía trước", right: "Bên phải" };
const STATUS_LABEL = { queued: "Đang chờ", processing: "Đang xử lý", done: "Xong", failed: "Lỗi", cancelled: "Đã hủy" };
const DENSITY_BINS = 30;
const PLAY_ICON = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 1.2v9.6L10.4 6z" fill="currentColor"/></svg>';

const state = {
  jobId: null, job: null, eventsSource: null, pollTimer: null, heartbeatTimer: null,
  bufferSafetyTimer: null, captionTimer: null, insightsThrottleAt: 0,
  keyframes: [], detections: [], events: [], seenAlertIds: new Set(),
  generation: 0, duration: 0, fps: 25, videoWidth: 0, videoHeight: 0,
  bufferAheadSec: 5.0, bufferTargetBase: 0, bufferMaxTs: 0, pendingTts: 0,
  isBuffering: false, isScrubbing: false, programmaticSeek: false,
  videoPlaybackRate: 1.0, userCustomVideoSpeed: false, videoMuted: false,
  voicePlaybackRate: 1.4, userCustomSpeed: false,
  cutoffOnPass: true, userCustomCutoff: false, cutoffGraceSec: 0.25,
  liveAudioEnabled: true, currentAudio: null, currentAudioMeta: null, manualAudio: null,
  overlayActive: false, overlayHandle: null, overlayMode: null, lastClockTime: 0,
};

function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "html") n.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2).toLowerCase(), v);
    else n.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children) if (c != null) n.append(c);
  return n;
}
function svg(tag, attrs = {}) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, String(v));
  return n;
}
const formatTime = (s) => { s = Math.max(0, Math.floor(Number(s) || 0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
const formatClock = (ep) => ep ? new Date(ep * 1000).toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" }) : "–";
const formatMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms || 0)} ms`);
const displayName = (j) => j.input_name || String(j.input_path || "").split(/[\\/]/).pop() || `Job ${j.id}`;
const laneOf = (ev) => POSITION_LABEL[ev.position] ? ev.position : (/bên trái/i.test(ev.spoken_text || "") ? "left" : (/bên phải/i.test(ev.spoken_text || "") ? "right" : "front"));
async function api(url, opts) {
  const res = await fetch(url, opts), data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || data.description || `HTTP ${res.status}`);
  return data;
}

/* ------------------------------------------------------------------ Health & Upload */

async function loadHealth() {
  const chip = $("server-status");
  try {
    const h = await api("/api/health"), rt = h.realtime || {}, tts = rt.tts || {};
    if (chip) {
      const fake = h.fake || h.fake_mode;
      chip.className = `status-chip ${fake ? "fake" : "real"}`;
      chip.querySelector("span").textContent = fake ? "Chế độ mô phỏng (Fake)" : "Sẵn sàng nhận diện";
    }
    setText("accept-hint", `Hỗ trợ ${(h.accept || []).join(", ")}. Tối đa ${h.max_upload_mb} MB.`);
    $("file-input")?.setAttribute("accept", (h.accept || []).join(","));
    const stride = $("frame-stride-input");
    if (stride && !stride.dataset.userEdited && Number(h.frame_stride) >= 1) stride.value = String(h.frame_stride);
    if (rt.buffer_ahead_sec != null) state.bufferAheadSec = Number(rt.buffer_ahead_sec) || 5.0;
    if (!state.userCustomSpeed && tts.playback_rate != null) { state.voicePlaybackRate = Number(tts.playback_rate) || 1.4; updateSpeedSelects(state.voicePlaybackRate); }
    if (!state.userCustomCutoff && tts.cutoff_on_pass != null) { state.cutoffOnPass = Boolean(tts.cutoff_on_pass); updateCutoffBtn(state.cutoffOnPass); }
    if (tts.cutoff_grace_sec != null) state.cutoffGraceSec = Number(tts.cutoff_grace_sec) || 0.25;
    if (!state.userCustomVideoSpeed && rt.video_playback_rate != null) {
      state.videoPlaybackRate = Number(rt.video_playback_rate) || 1.0;
      if ($("video-speed-default")) $("video-speed-default").value = state.videoPlaybackRate.toFixed(2).replace(/0$/, "");
    }
  } catch { if (chip) { chip.className = "status-chip down"; chip.querySelector("span").textContent = "Mất kết nối server"; } }
}

function setupUpload() {
  const form = $("upload-form"), input = $("file-input"), drop = $("drop-zone");
  if (!form || !input || !drop) return;
  const showFile = () => {
    const f = input.files?.[0];
    setHidden("file-name", !f); setText("file-name", f ? `${f.name} (${(f.size / 1048576).toFixed(1)} MB)` : ""); setText("form-error", "");
  };
  input.addEventListener("change", showFile);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragging"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("dragging"); if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; showFile(); } });
  on("frame-stride-input", "input", (e) => { e.target.dataset.userEdited = "1"; });
  on("video-speed-default", "change", (e) => { state.videoPlaybackRate = Number(e.target.value) || 1.0; state.userCustomVideoSpeed = true; });
  on("video-mute-default", "change", (e) => setVideoMuted(Boolean(e.target.checked)));

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const file = input.files?.[0];
    if (!file) return setText("form-error", "Hãy chọn một file video hoặc ảnh trước.");
    setText("form-error", "");
    const fd = new FormData(form);
    if ($("frame-stride-input") && $("frame-stride-input").value) fd.set("frame_stride", $("frame-stride-input").value);
    if ($("video-speed-default")) fd.set("playback_rate", $("video-speed-default").value || "1.0");
    state.videoMuted = Boolean($("video-mute-default")?.checked);
    unlockAudio();
    if ($("submit-btn")) $("submit-btn").disabled = true;
    setHidden("upload-progress", false);
    const xhr = new XMLHttpRequest();
    xhr.upload.addEventListener("progress", (ev) => {
      if (!ev.lengthComputable) return;
      const pct = Math.round((ev.loaded / ev.total) * 100);
      setText("upload-pct", `${pct}%`);
      if ($("upload-fill")) $("upload-fill").style.width = `${pct}%`;
    });
    const done = () => { if ($("submit-btn")) $("submit-btn").disabled = false; setHidden("upload-progress", true); };
    xhr.addEventListener("load", () => {
      done();
      let d = {}; try { d = JSON.parse(xhr.responseText || "{}"); } catch {}
      if (xhr.status >= 200 && xhr.status < 300 && (d.job_id || d.id)) location.hash = `#/job/${d.job_id || d.id}`;
      else setText("form-error", d.error || d.description || "Không thể tải file lên.");
    });
    xhr.addEventListener("error", () => { done(); setText("form-error", "Lỗi mạng khi tải file lên."); });
    xhr.open("POST", "/api/jobs"); xhr.send(fd);
  });
}

/* ------------------------------------------------------------------ Job Lifecycle */

function clearJobArtifacts() {
  if (state.eventsSource) { state.eventsSource.close(); state.eventsSource = null; }
  clearInterval(state.pollTimer); clearInterval(state.heartbeatTimer);
  clearTimeout(state.bufferSafetyTimer); clearTimeout(state.captionTimer);
  state.pollTimer = state.heartbeatTimer = state.bufferSafetyTimer = state.captionTimer = null;
  stopOverlayLoop(); interruptVoice();
  const v = $("result-video"); if (v) { v.pause(); v.removeAttribute("src"); v.load(); }
  const c = $("overlay-canvas"); c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
}

function showUploadView() { clearJobArtifacts(); state.jobId = state.job = null; setHidden("job-view", true); setHidden("home", false); loadHistory(); }

function showJobView(jobId) {
  clearJobArtifacts();
  Object.assign(state, { jobId, job: null, keyframes: [], detections: [], events: [], seenAlertIds: new Set(), generation: 0, duration: 0, fps: 25, videoWidth: 0, videoHeight: 0, bufferTargetBase: 0, bufferMaxTs: 0, pendingTts: 0, isBuffering: false, lastClockTime: 0 });
  updateLiveAudioBtn(state.liveAudioEnabled); updateCutoffBtn(state.cutoffOnPass); updateSpeedSelects(state.voicePlaybackRate);
  setHidden("home", true); setHidden("job-view", false);
  for (const id of ["result", "insights", "events-card", "error-panel", "download-link", "live-bar", "buffer-notice"]) setHidden(id, true);
  setHidden("progress-panel", false); setText("job-title", `Job ${jobId}`); setText("stage-text", "Đang tải thông tin…");
  if ($("progress-fill")) $("progress-fill").className = "track-fill indeterminate";
  window.scrollTo(0, 0); initJobWorkflow(jobId);
}

async function initJobWorkflow(jobId) {
  let job;
  try { job = await api(`/api/jobs/${jobId}`); }
  catch (err) { if (state.jobId === jobId) { setText("stage-text", err.message); if ($("progress-fill")) $("progress-fill").className = "track-fill failed"; } return; }
  if (state.jobId !== jobId) return;
  state.job = job; setText("job-title", displayName(job)); renderJobMeta(job); loadHistory();
  if (job.status === "failed" || job.status === "cancelled") return showError(job.error_message || job.error || "Phiên xử lý thất bại.");
  if (job.input_type === "image") return job.status === "done" ? openCompletedImage(job) : pollImageJob(jobId);
  state.videoPlaybackRate = Number(job.playback_rate) || state.videoPlaybackRate || 1.0;
  return job.status === "done" ? openCompletedVideo(job) : startLiveVideoSession(job);
}

function showError(msg) { for (const id of ["progress-panel", "result", "live-bar", "buffer-notice"]) setHidden(id, true); setHidden("error-panel", false); setText("error-message", msg); }

function pollImageJob(jobId) {
  state.pollTimer = setInterval(async () => {
    if (state.jobId !== jobId) return clearInterval(state.pollTimer);
    try {
      const job = await api(`/api/jobs/${jobId}`);
      if (state.jobId !== jobId) return;
      state.job = job;
      if (job.status === "done") { clearInterval(state.pollTimer); openCompletedImage(job); loadHistory(); }
      else if (job.status === "failed") { clearInterval(state.pollTimer); showError(job.error_message || "Xử lý ảnh thất bại."); loadHistory(); }
    } catch {}
  }, 500);
}

async function openCompletedImage(job) {
  const [events, detections] = await Promise.all([api(`/api/jobs/${job.id}/voice-events`).catch(() => []), api(`/api/jobs/${job.id}/detections`).catch(() => [])]);
  if (state.jobId !== job.id) return;
  state.events = events; state.detections = detections;
  for (const id of ["progress-panel", "result-video", "overlay-canvas", "live-stream", "video-scrubber-wrap", "road-wrap"]) setHidden(id, true);
  for (const id of ["result", "insights", "events-card"]) setHidden(id, false);
  const img = $("result-image"); if (img) { img.hidden = false; img.src = `${job.result_url}?t=${Date.now()}`; }
  setHidden("download-link", !job.download_url); if ($("download-link")) $("download-link").href = job.download_url || "#";
  syncVideoSpeedBarVisibility(); renderHud(job); renderEvents(false); renderInsights();
}

async function openCompletedVideo(job) {
  const [events, detections] = await Promise.all([api(`/api/jobs/${job.id}/voice-events`).catch(() => []), api(`/api/jobs/${job.id}/detections`).catch(() => [])]);
  if (state.jobId !== job.id) return;
  const detById = new Map(detections.map((d) => [d.id, d]));
  state.events = events.map((ev) => {
    const det = detById.get(ev.detection_id);
    return { ...ev, label: ev.label || det?.label || "", class_id: ev.class_id ?? (det ? Number(det.class_id) : null), played: false };
  }); state.detections = detections; state.generation = 0;
  const byTs = new Map();
  for (const d of detections) {
    const ts = Number(d.timestamp_sec) || 0;
    if (!byTs.has(ts)) byTs.set(ts, []);
    byTs.get(ts).push({ bbox: d.bbox || [Number(d.x1), Number(d.y1), Number(d.x2), Number(d.y2)], label: d.label, class_id: Number(d.class_id), confidence: Number(d.confidence), position: d.position || "front" });
  }
  const ttl = Math.max(1.2, ((Number(job.frame_stride) || 15) / 25) * 1.6);
  state.keyframes = Array.from(byTs.entries()).sort((a, b) => a[0] - b[0]).map(([ts, dets]) => ({ ts, generation: 0, ttl_sec: ttl, detections: dets }));
  prepareVideoStage(job, false); renderHud(job); renderEvents(true); renderInsights(); startOverlayLoop();
}

function prepareVideoStage(job, isLive) {
  for (const id of ["progress-panel", "live-stream", "result-image"]) setHidden(id, true);
  for (const id of ["result", "video-scrubber-wrap", "road-wrap", "insights", "events-card", "overlay-canvas"]) setHidden(id, false);
  setHidden("live-bar", !isLive); setHidden("cancel-job-btn", !isLive);
  if ($("cancel-job-btn")) $("cancel-job-btn").disabled = false;
  setHidden("download-link", !job.download_url); if ($("download-link")) $("download-link").href = job.download_url || "#";
  const video = $("result-video");
  if (video) {
    video.hidden = false; video.controls = true;
    video.src = job.source_url || job.result_url || `/api/jobs/${job.id}/source`;
    applyVideoPlaybackRate(video, state.videoPlaybackRate); updateVideoSpeedButtons(state.videoPlaybackRate); setVideoMuted(state.videoMuted);
  }
  syncVideoSpeedBarVisibility();
}

/* ------------------------------------------------------------------ Live SSE + Buffer + Heartbeat */

function startLiveVideoSession(job) {
  prepareVideoStage(job, true);
  state.bufferAheadSec = Number(job.buffer_ahead_sec ?? state.bufferAheadSec ?? 5.0);
  state.bufferTargetBase = 0;
  setBufferingState(true, `Đang đệm ${state.bufferAheadSec.toFixed(0)}s dữ liệu video…`);
  const es = new EventSource(job.events_url || `/api/jobs/${job.id}/events`);
  state.eventsSource = es;

  es.addEventListener("boxes", (e) => {
    const d = JSON.parse(e.data), gen = Number(d.generation ?? 0), dets = d.detections || [];
    if (d.duration_sec > 0) state.duration = d.duration_sec;
    if (d.fps > 0) state.fps = d.fps;
    if (d.width > 0) state.videoWidth = d.width;
    if (d.height > 0) state.videoHeight = d.height;
    if (d.pending_tts != null) state.pendingTts = d.pending_tts;
    if (gen >= state.generation) { state.generation = gen; state.bufferMaxTs = Math.max(state.bufferMaxTs, Number(d.timestamp_sec) || 0); }
    state.keyframes.push({ ts: Number(d.timestamp_sec) || 0, generation: gen, ttl_sec: Number(d.ttl_sec) || 1.2, detections: dets });
    state.keyframes.sort((a, b) => a.ts - b.ts);
    for (const det of dets) state.detections.push({ ...det, frame_index: d.frame_index, timestamp_sec: d.timestamp_sec });

    Object.assign(state.job, { fps: d.fps, infer_fps: d.infer_fps, unique_sign_count: d.unique_sign_count, voice_play_count: d.voice_play_count, dropped_frames: d.dropped_frames,
      progress: { ...(state.job.progress || {}), fps: d.fps, infer_fps: d.infer_fps, frame_count: Math.round((d.duration_sec || 0) * (d.fps || 25)), unique_sign_count: d.unique_sign_count, voice_play_count: d.voice_play_count } });
    if ($("live-fill")) $("live-fill").style.width = `${Math.min(100, d.progress_pct || 0)}%`;
    setText("live-detail", `Khung #${d.frame_index} (${formatTime(d.timestamp_sec)}) · ${(d.infer_fps || 0).toFixed(1)} infer/s · ${d.unique_sign_count || 0} biển · bỏ qua ${d.dropped_frames || 0}`);
    renderHud(state.job);
    const now = performance.now();
    if (now - state.insightsThrottleAt > 600) { state.insightsThrottleAt = now; drawMarkers(); renderInsights(); }
    evaluateBufferReady();
  });

  es.addEventListener("alert", (e) => {
    const d = JSON.parse(e.data), aid = d.alert_id || d.id;
    if (aid && state.seenAlertIds.has(aid)) return;
    if (aid) state.seenAlertIds.add(aid);
    if (d.pending_tts != null) state.pendingTts = d.pending_tts;
    state.events.push({ id: aid, alert_id: aid, spoken_text: d.spoken_text || d.text || "", position: d.position || "front", label: d.label || "", class_id: d.class_id ?? null, timestamp_sec: Number(d.timestamp_sec) || 0, audio_url: d.audio_url || null, played: false });
    state.events.sort((a, b) => a.timestamp_sec - b.timestamp_sec);
    renderEvents(true); evaluateBufferReady();
  });

  es.addEventListener("tts_idle", () => { state.pendingTts = 0; evaluateBufferReady(); });
  es.addEventListener("status", (e) => {
    const d = JSON.parse(e.data); Object.assign(state.job, d);
    if (d.status === "failed" || d.status === "cancelled") { es.close(); state.eventsSource = null; clearInterval(state.heartbeatTimer); setBufferingState(false); showError(d.error || "Phiên phân tích đã dừng."); loadHistory(); }
  });
  es.addEventListener("done", async (e) => {
    Object.assign(state.job, JSON.parse(e.data), { status: "done" });
    state.pendingTts = 0; es.close(); state.eventsSource = null; clearInterval(state.heartbeatTimer);
    setText("live-status-text", "Đã hoàn tất nhận diện"); if ($("live-fill")) { $("live-fill").style.width = "100%"; $("live-fill").classList.add("done"); }
    setHidden("cancel-job-btn", true); evaluateBufferReady();
    try { const fresh = await api(`/api/jobs/${job.id}`); if (state.jobId === job.id) { state.job = { ...state.job, ...fresh }; renderHud(state.job); renderInsights(); drawMarkers(); loadHistory(); } } catch {}
  });
  state.heartbeatTimer = setInterval(() => sendPlaybackHeartbeat(), 350); startOverlayLoop();
}
function setBufferingState(active, text = "") {
  state.isBuffering = active; setHidden("buffer-notice", !active);
  if (active && text) setText("buffer-text", text);
  clearTimeout(state.bufferSafetyTimer);
  if (active) {
    const v = $("result-video"); if (v && !v.paused) v.pause();
    state.bufferSafetyTimer = setTimeout(() => { if (state.isBuffering) { setBufferingState(false); $("result-video")?.play().catch(() => {}); } }, 12000);
  }
}
function evaluateBufferReady() {
  if (!state.isBuffering) return;
  const target = Math.min(state.duration > 0 ? state.duration : 999999, state.bufferTargetBase + Math.min(state.bufferAheadSec, 5.0));
  if (state.job?.status === "done" || (state.bufferMaxTs >= target - 0.25 && state.pendingTts === 0)) { setBufferingState(false); const v = $("result-video"); if (v && v.paused) v.play().catch(() => {}); }
}
function sendPlaybackHeartbeat(extra = {}) {
  const v = $("result-video"); if (!state.jobId || !state.eventsSource || !v) return;
  fetch(`/api/jobs/${state.jobId}/playback`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ timestamp_sec: Number(v.currentTime) || 0, playing: !v.paused && !v.ended && !state.isBuffering, playback_rate: state.videoPlaybackRate, buffer_ahead_sec: state.bufferAheadSec, ...extra }) }).catch(() => {});
}

/* ------------------------------------------------------------------ 60 FPS Canvas Interpolator */

function startOverlayLoop() { stopOverlayLoop(); state.overlayActive = true; scheduleOverlay(); }
function stopOverlayLoop() {
  state.overlayActive = false;
  const v = $("result-video");
  if (state.overlayHandle != null) {
    if (state.overlayMode === "rvfc" && v?.cancelVideoFrameCallback) v.cancelVideoFrameCallback(state.overlayHandle);
    else cancelAnimationFrame(state.overlayHandle);
    state.overlayHandle = null;
  }
}

function scheduleOverlay() {
  if (!state.overlayActive) return;
  const video = $("result-video");
  if (!video) return;
  const onFrame = (_, meta) => {
    if (!state.overlayActive) return;
    try {
      const t = meta && Number.isFinite(meta.mediaTime) ? meta.mediaTime : (video.currentTime || 0);
      renderOverlay(t); onVideoClockTick(t);
    } finally { scheduleOverlay(); }
  };
  if (typeof video.requestVideoFrameCallback === "function") { state.overlayMode = "rvfc"; state.overlayHandle = video.requestVideoFrameCallback(onFrame); }
  else { state.overlayMode = "raf"; state.overlayHandle = requestAnimationFrame(() => onFrame(null, null)); }
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath(); ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad); ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad); ctx.arcTo(x, y, x + w, y, rad); ctx.closePath();
}

function renderOverlay(mediaTime) {
  const canvas = $("overlay-canvas"), video = $("result-video");
  if (!canvas || !video || video.hidden) return;
  const cRect = canvas.getBoundingClientRect(), vRect = video.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const bw = Math.max(1, Math.round(cRect.width * dpr)), bh = Math.max(1, Math.round(cRect.height * dpr));
  if (canvas.width !== bw || canvas.height !== bh) { canvas.width = bw; canvas.height = bh; }
  const ctx = canvas.getContext("2d"); if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, cRect.width, cRect.height);

  const vw = video.videoWidth || state.videoWidth, vh = video.videoHeight || state.videoHeight;
  if (!vw || !vh || !vRect.width || !vRect.height) return;

  let prevKf = null;
  for (let i = state.keyframes.length - 1; i >= 0; i--) {
    const kf = state.keyframes[i];
    if (kf.generation === state.generation && kf.ts <= mediaTime + 0.04) { prevKf = kf; break; }
  }
  if (!prevKf || mediaTime - prevKf.ts > Math.max(1.2, prevKf.ttl_sec || 1.2)) return;

  const nextKf = state.keyframes.find((kf) => kf.generation === state.generation && kf.ts > prevKf.ts && kf.ts - prevKf.ts <= 2.0);
  let boxes = prevKf.detections || [];
  if (nextKf && mediaTime >= prevKf.ts && mediaTime <= nextKf.ts && nextKf.detections?.length) {
    const alpha = (mediaTime - prevKf.ts) / Math.max(0.001, nextKf.ts - prevKf.ts), used = new Set();
    boxes = boxes.map((d) => {
      const cx1 = (d.bbox[0] + d.bbox[2]) / 2, cy1 = (d.bbox[1] + d.bbox[3]) / 2;
      let bestIdx = -1, bestDist = 0.35 * vw;
      nextKf.detections.forEach((m, idx) => {
        if (used.has(idx) || m.class_id !== d.class_id) return;
        const dist = Math.hypot((m.bbox[0] + m.bbox[2]) / 2 - cx1, (m.bbox[1] + m.bbox[3]) / 2 - cy1);
        if (dist < bestDist) { bestDist = dist; bestIdx = idx; }
      });
      if (bestIdx < 0) return d;
      used.add(bestIdx);
      const mb = nextKf.detections[bestIdx].bbox;
      return { ...d, bbox: d.bbox.map((v, k) => v + (mb[k] - v) * alpha) };
    });
  }

  const scale = Math.min(vRect.width / vw, vRect.height / vh), drawW = vw * scale, drawH = vh * scale;
  const offX = (vRect.left - cRect.left) + (vRect.width - drawW) / 2, offY = (vRect.top - cRect.top) + (vRect.height - drawH) / 2;
  ctx.font = "600 12px Inter, system-ui, sans-serif"; ctx.textBaseline = "middle";
  for (const det of boxes) {
    const [x1, y1, x2, y2] = det.bbox;
    const rx = offX + x1 * scale, ry = offY + y1 * scale, rw = Math.max(4, (x2 - x1) * scale), rh = Math.max(4, (y2 - y1) * scale);
    drawRoundedRect(ctx, rx, ry, rw, rh, 6);
    ctx.fillStyle = "rgba(46, 158, 87, 0.12)"; ctx.fill(); ctx.lineWidth = 2.5; ctx.strokeStyle = "#2E9E57"; ctx.stroke();

    const tag = `${det.label} · ${POSITION_LABEL[det.position] || "Phía trước"} · ${Math.round((det.confidence || 0) * 100)}%`;
    const padX = 7, bhB = 22, bwB = ctx.measureText(tag).width + padX * 2;
    const bx = Math.max(offX, Math.min(offX + drawW - bwB, rx)), by = ry - bhB - 4 >= offY ? ry - bhB - 4 : Math.min(offY + drawH - bhB, ry + 4);
    drawRoundedRect(ctx, bx, by, bwB, bhB, 6);
    ctx.fillStyle = "rgba(14, 17, 21, 0.86)"; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = "#2E9E57"; ctx.stroke();
    ctx.fillStyle = "#FFFFFF"; ctx.fillText(tag, bx + padX, by + bhB / 2);
  }
}

/* ------------------------------------------------------------------ Zero-Lag Voice Alerts & Sync */

function unlockAudio() { try { const C = window.AudioContext || window.webkitAudioContext; if (C) new C().resume().catch(() => {}); } catch {} }
function showCaption(text, sec = 3) {
  setText("caption", text); setHidden("caption", !text); clearTimeout(state.captionTimer);
  if (text) state.captionTimer = setTimeout(() => setHidden("caption", true), sec * 1000);
}
function interruptVoice() {
  if (state.currentAudio) {
    const old = state.currentAudio;
    old._aborted = true;
    state.currentAudio = null;
    try { old.pause(); } catch {}
  }
  state.currentAudioMeta = null;
  if ("speechSynthesis" in window) { try { window.speechSynthesis.cancel(); } catch {} }
}
function speakFallback(text) {
  if (!text || !("speechSynthesis" in window)) return;
  try {
    const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
    const viVoice = voices.find((v) => String(v.lang || "").toLowerCase().startsWith("vi"));
    // Không bao giờ dùng giọng tiếng Anh (như Microsoft David/Zira) để đọc tiếng Việt
    if (!viVoice) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text); u.lang = "vi-VN"; u.voice = viVoice;
    u.rate = Math.max(0.5, Math.min(2.0, state.voicePlaybackRate || 1.4));
    u.onend = () => showCaption("", 0); window.speechSynthesis.speak(u);
  } catch {}
}
function isSignPresentInFrame(meta, mediaTime) {
  const kfs = state.keyframes;
  if (!kfs.length) return true;
  let prev = null, next = null;
  for (let i = 0; i < kfs.length; i++) {
    if (kfs[i].ts <= mediaTime + 0.05) prev = kfs[i];
    else { next = kfs[i]; break; }
  }
  // Chưa có khung khóa nào tại hoặc sau thời điểm biển xuất hiện -> không cắt sớm
  if (!prev || prev.ts < meta.timestamp_sec - 0.05) return true;
  const matches = (d) => (meta.class_id != null && Number(d.class_id) === Number(meta.class_id)) || (meta.label && d.label === meta.label);
  const ttl = prev.ttl_sec || 1.2;
  if (mediaTime - prev.ts <= ttl && (prev.detections || []).some(matches)) return true;
  if (next && next.ts - mediaTime <= ttl && (next.detections || []).some(matches)) return true;
  return false;
}
function playAlertAudio(ev) {
  interruptVoice(); showCaption(ev.spoken_text, 3.2);
  if (!state.liveAudioEnabled) return;
  if (!ev.audio_url) return speakFallback(ev.spoken_text);
  const audio = new Audio(ev.audio_url); audio._aborted = false; audio.playbackRate = state.voicePlaybackRate; audio.preservesPitch = true;
  const nowSec = Math.max(ev.timestamp_sec, Number($("result-video")?.currentTime) || ev.timestamp_sec);
  state.currentAudio = audio; state.currentAudioMeta = { timestamp_sec: ev.timestamp_sec, class_id: ev.class_id ?? null, label: ev.label || "", lastSeenAt: nowSec };
  const clear = () => { if (state.currentAudio === audio) { state.currentAudio = null; state.currentAudioMeta = null; } };
  audio.addEventListener("ended", () => { if (audio._aborted) return; clear(); showCaption("", 0); }, { once: true });
  audio.addEventListener("error", () => { if (audio._aborted) return; clear(); speakFallback(ev.spoken_text); }, { once: true });
  audio.play().catch((err) => {
    if (audio._aborted) return;
    clear();
    if (err?.name !== "NotAllowedError" && err?.name !== "AbortError") speakFallback(ev.spoken_text);
  });
}
function checkAlerts(mediaTime) {
  // Cutoff voice on track_lost / passed sign when cutoffOnPass is enabled
  if (state.cutoffOnPass && state.currentAudio && state.currentAudioMeta) {
    const meta = state.currentAudioMeta;
    if (meta.class_id != null || meta.label) {
      if (isSignPresentInFrame(meta, mediaTime)) meta.lastSeenAt = mediaTime;
      else if (mediaTime - meta.lastSeenAt >= state.cutoffGraceSec) interruptVoice();
    }
  }
  const v = $("result-video"); if (!v || v.paused) return;
  // Chờ câu đang đọc phát xong (tránh 2-3 biển cùng mốc giây cắt ngang nhau mỗi 16ms)
  if (state.currentAudio && !state.currentAudio.paused && !state.currentAudio.ended) return;
  for (const ev of state.events) {
    if (!ev.played && mediaTime >= ev.timestamp_sec - 0.05 && mediaTime - ev.timestamp_sec <= 2.5) { ev.played = true; playAlertAudio(ev); break; }
  }
}
function onVideoClockTick(t) {
  if (Math.abs(t - state.lastClockTime) < 0.02 && $("result-video")?.paused) return;
  state.lastClockTime = t; updateScrubberUI(t);
  if ($("playhead") && state.duration > 0) $("playhead").style.setProperty("--p", Math.min(1, Math.max(0, t / state.duration)));
  checkAlerts(t);
  const idx = state.events.findIndex((ev) => t >= ev.timestamp_sec - 0.2 && t <= ev.timestamp_sec + 2.5);
  document.querySelectorAll("#events li").forEach((li, i) => li.classList.toggle("active", i === idx));
  document.querySelectorAll("#road .marker").forEach((m, i) => m.classList.toggle("active", i === idx));
}

/* ------------------------------------------------------------------ Speed, Mute & Seek Controls */

function applyVideoPlaybackRate(video, rate) {
  if (!video) return;
  const r = Math.max(0.25, Math.min(2.0, Number(rate) || 1.0));
  video.playbackRate = r; video.defaultPlaybackRate = r;
  if ("preservesPitch" in video) video.preservesPitch = true;
}
function updateVideoSpeedButtons(rate) {
  const r = Number(rate) || 1.0;
  document.querySelectorAll(".video-speed-btn").forEach((b) => { const a = Math.abs(Number(b.dataset.rate) - r) < 0.02; b.classList.toggle("active", a); b.setAttribute("aria-pressed", String(a)); });
}
function syncVideoSpeedBarVisibility() { const v = $("result-video"); setHidden("video-speed-bar", !v || v.hidden); }
function setVideoPlaybackRate(rate, userInitiated = false) {
  const r = Math.max(0.25, Math.min(2.0, Number(rate) || 1.0));
  state.videoPlaybackRate = r; if (userInitiated) state.userCustomVideoSpeed = true;
  applyVideoPlaybackRate($("result-video"), r); updateVideoSpeedButtons(r); sendPlaybackHeartbeat({ playback_rate: r });
}
function setVideoMuted(muted) {
  state.videoMuted = Boolean(muted); if ($("result-video")) $("result-video").muted = state.videoMuted;
  const b = $("video-mute-btn"), lb = $("live-video-mute-btn");
  if (b) { b.classList.toggle("muted", state.videoMuted); b.setAttribute("aria-pressed", String(state.videoMuted)); b.querySelector(".audio-icon.on")?.toggleAttribute("hidden", state.videoMuted); b.querySelector(".audio-icon.off")?.toggleAttribute("hidden", !state.videoMuted); }
  setText("video-mute-label", state.videoMuted ? "Tắt âm" : "Âm video");
  if (lb) { lb.classList.toggle("active", state.videoMuted); lb.setAttribute("aria-pressed", String(state.videoMuted)); lb.querySelector("span").textContent = state.videoMuted ? "Âm video: Tắt" : "Âm video: Bật"; }
}
function updateLiveAudioBtn(en) {
  state.liveAudioEnabled = en; const b = $("live-audio-btn"); if (!b) return;
  b.classList.toggle("muted", !en); b.setAttribute("aria-pressed", String(en));
  b.querySelector(".audio-icon.on")?.toggleAttribute("hidden", !en); b.querySelector(".audio-icon.off")?.toggleAttribute("hidden", en);
  setText("live-audio-label", en ? "Giọng nói: Bật" : "Giọng nói: Tắt");
}
function updateCutoffBtn(en) {
  state.cutoffOnPass = en; const b = $("live-cutoff-btn");
  if (b) { b.classList.toggle("active", en); b.setAttribute("aria-pressed", String(en)); b.querySelector("span").textContent = en ? "Qua biển: Tự ngắt" : "Qua biển: Đọc hết"; }
}
function updateSpeedSelects(rate) { if ($("live-speed-select")) $("live-speed-select").value = String(rate); }
function updateScrubberUI(curSec) {
  setText("current-time-text", formatTime(curSec));
  if (state.duration > 0) setText("duration-time-text", formatTime(state.duration));
  const sc = $("video-scrubber");
  if (sc && !state.isScrubbing && state.duration > 0) sc.value = Math.min(100, Math.max(0, (curSec / state.duration) * 100)).toFixed(1);
}
function seekTo(sec) {
  const video = $("result-video"); if (!video || video.hidden) return;
  const targetSec = Math.max(0, Math.min(Number(sec) || 0, state.duration > 0 ? state.duration : (video.duration || 999999)));
  interruptVoice();
  for (const ev of state.events) ev.played = ev.timestamp_sec < targetSec - 0.05;
  state.programmaticSeek = true; video.currentTime = targetSec; updateScrubberUI(targetSec);
  if (state.eventsSource && state.job?.status === "processing") {
    const genKfs = state.keyframes.filter((k) => k.generation === state.generation), minTs = genKfs.length ? genKfs[0].ts : 0;
    if (targetSec < minTs - 0.5 || targetSec > state.bufferMaxTs + 0.25) {
      state.generation += 1; state.bufferTargetBase = targetSec; state.bufferMaxTs = targetSec;
      setBufferingState(true, `Đang đệm dữ liệu từ ${formatTime(targetSec)}…`);
      sendPlaybackHeartbeat({ timestamp_sec: targetSec, playing: false, seek: true, seeked: true });
      return;
    }
    sendPlaybackHeartbeat({ timestamp_sec: targetSec, playing: !video.paused });
  }
  if (!state.isBuffering && video.paused) video.play().catch(() => {});
}

/* ------------------------------------------------------------------ Panels: HUD, Road, Events, Insights, History */

function renderJobMeta(job) {
  const items = [el("li", {}, MODEL_LABEL[job.model_name] || job.model_name), el("li", {}, job.input_type === "image" ? "Ảnh" : "Video"), el("li", {}, `Gửi lúc ${formatClock(job.created_at)}`)];
  if (job.frame_stride) items.push(el("li", { class: "num" }, `Mỗi ${job.frame_stride} frame`));
  $("job-meta")?.replaceChildren(...items);
}
function renderHud(job) {
  const p = job?.progress || {}, fpsVal = job.infer_fps || p.fps;
  const items = [el("li", { class: "live" }, MODEL_LABEL[job.model_name] || job.model_name)];
  if (fpsVal) items.push(el("li", {}, el("b", {}, Number(fpsVal).toFixed(1)), " khung/giây"));
  items.push(el("li", {}, el("b", {}, String(job.unique_sign_count ?? p.unique_sign_count ?? state.events.length)), " biển báo"));
  items.push(el("li", {}, el("b", {}, String(job.voice_play_count ?? p.voice_play_count ?? state.events.length)), " lần đọc cảnh báo"));
  $("hud")?.replaceChildren(...items);
}
function drawMarkers() {
  const road = $("road"); if (!road) return;
  road.querySelectorAll(".marker").forEach((m) => m.remove());
  const dur = state.duration || $("result-video")?.duration || 0;
  if (!Number.isFinite(dur) || dur <= 0) return;
  state.duration = dur; setText("road-end", formatTime(dur)); setText("duration-time-text", formatTime(dur));
  state.events.forEach((ev, i) => {
    const lane = road.querySelector(`.lane[data-lane="${laneOf(ev)}"]`); if (!lane) return;
    const m = el("button", { class: "marker", type: "button", "data-index": i, title: `${formatTime(ev.timestamp_sec)}: ${ev.spoken_text}`, onclick: (e) => { e.stopPropagation(); seekTo(ev.timestamp_sec); } });
    m.style.left = `${Math.min(100, (100 * ev.timestamp_sec) / dur)}%`; lane.append(m);
  });
}
function renderEvents(isVideo) {
  const list = $("events"); if (!list) return;
  list.replaceChildren(); setHidden("events-empty", state.events.length > 0); list.hidden = state.events.length === 0;
  state.events.forEach((ev, i) => {
    const timeEl = isVideo ? el("button", { class: "tl-time", type: "button", onclick: () => seekTo(ev.timestamp_sec) }, formatTime(ev.timestamp_sec)) : el("span", { class: "tl-time" }, "–");
    const playBtn = el("button", {
      class: "tl-play", type: "button", title: "Nghe câu cảnh báo", html: PLAY_ICON,
      onclick: () => {
        if (state.manualAudio) { try { state.manualAudio.pause(); } catch {} state.manualAudio = null; }
        if (!ev.audio_url) return speakFallback(ev.spoken_text);
        const a = new Audio(ev.audio_url); a.playbackRate = state.voicePlaybackRate; a.preservesPitch = true; state.manualAudio = a;
        a.addEventListener("error", () => speakFallback(ev.spoken_text), { once: true });
        a.play().catch(() => speakFallback(ev.spoken_text));
      },
    });
    list.append(el("li", { "data-index": i }, timeEl, el("span", { class: "tl-dot", "aria-hidden": "true" }), el("span", { class: "tl-text" }, ev.spoken_text), el("span", { class: "tl-lane" }, POSITION_LABEL[laneOf(ev)] || ev.position), playBtn));
  });
  if (isVideo) drawMarkers();
}
function renderInsights() {
  const job = state.job; if (!job) return;
  const p = job.progress || {}, videoFps = job.fps || p.fps || 25, stride = Number(job.frame_stride) || 1, inferFps = job.infer_fps || p.infer_fps;
  const ratio = inferFps ? (inferFps * stride) / videoFps : (job.input_type === "video" && state.duration && job.total_time_ms ? state.duration / (job.total_time_ms / 1000) : null);
  if ($("ins-speed")) {
    const g = svg("svg", { viewBox: "0 0 120 64", role: "img" }), arc = "M10 58 A50 50 0 0 1 110 58";
    g.append(svg("path", { d: arc, class: "gauge-track", pathLength: 100 }));
    if (ratio != null) g.append(svg("path", { d: arc, class: `gauge-value${ratio < 1 ? " slow" : ""}`, pathLength: 100, "stroke-dasharray": `${Math.min(100, (ratio / 2) * 100)} 100` }));
    g.append(svg("line", { x1: 60, y1: 2, x2: 60, y2: 14, class: "gauge-tick" }));
    $("ins-speed").replaceChildren(el("div", {}, el("div", { class: "big" }, ratio != null ? `${ratio.toFixed(1)}×` : "–"), el("p", { class: "caption-sm" }, "so với thời gian thực")), g, el("p", { class: "caption-sm" }, ratio == null ? (job.input_type === "image" ? "Ảnh tĩnh." : "Đang tính toán…") : (ratio >= 1 ? "Kịp thời gian thực." : "Chậm hơn thời gian thực.")));
  }
  if ($("ins-position")) {
    const counts = { left: 0, front: 0, right: 0 }; state.events.forEach((ev) => { const l = laneOf(ev); if (counts[l] != null) counts[l] += 1; });
    const max = Math.max(1, ...Object.values(counts)), g = svg("svg", { viewBox: "0 0 120 80", role: "img" });
    const pt = (d, r) => [60 + r * Math.cos((d * Math.PI) / 180), 70 - r * Math.sin((d * Math.PI) / 180)];
    for (const [k, a1, a2] of [["left", 160, 112], ["front", 112, 68], ["right", 68, 20]]) {
      const [x1, y1] = pt(a1, 58), [x2, y2] = pt(a2, 58);
      g.append(svg("path", { d: `M60 70 L${x1} ${y1} A58 58 0 0 1 ${x2} ${y2} Z`, class: "fan-sector", "fill-opacity": (0.1 + 0.8 * (counts[k] / max)).toFixed(2) }));
    }
    g.append(svg("rect", { x: 54, y: 64, width: 12, height: 12, rx: 3, class: "fan-car" }));
    $("ins-position").replaceChildren(g, el("div", { class: "figure-row" }, ...Object.keys(counts).map((k) => el("div", {}, el("div", { class: "big" }, String(counts[k])), el("p", { class: "caption-sm" }, POSITION_LABEL[k])))));
  }
  if ($("ins-timing")) {
    const total = job.total_time_ms ?? 0, layer = job.layer_time_ms ?? 0, tts = job.tts_time_ms ?? 0;
    const parts = [["c-detect", "Nhận diện", Math.max(0, total - layer - tts)], ["c-layer", "Vẽ khung", layer], ["c-tts", "Giọng nói", tts]];
    const split = el("div", { class: "split" }, ...parts.map(([c, , ms]) => { const s = el("span", { class: c }); s.style.width = `${total ? (100 * ms) / total : 0}%`; return s; }));
    $("ins-timing").replaceChildren(el("div", {}, el("div", { class: "big" }, total >= 1000 ? (total / 1000).toFixed(1) : String(Math.round(total)), el("small", {}, total >= 1000 ? "giây" : "ms")), el("p", { class: "caption-sm" }, job.status === "done" ? "tổng thời gian xử lý" : "thời gian đã chạy")), split, el("ul", { class: "legend" }, ...parts.map(([c, l, ms]) => el("li", {}, el("i", { class: c }), l, el("b", {}, formatMs(ms))))));
  }
  if ($("ins-density")) {
    const dets = state.detections;
    if (job.input_type !== "video") $("ins-density").replaceChildren(el("div", {}, el("div", { class: "big" }, String(dets.length)), el("p", { class: "caption-sm" }, "biển báo trong ảnh")));
    else {
      const dur = state.duration || Math.max(0, ...dets.map((d) => d.timestamp_sec || 0)) || 1, bins = new Array(DENSITY_BINS).fill(0);
      for (const d of dets) bins[Math.min(DENSITY_BINS - 1, Math.floor(((d.timestamp_sec || 0) / dur) * DENSITY_BINS))] += 1;
      const max = Math.max(1, ...bins), frames = new Set(dets.map((d) => d.frame_index)).size;
      const chart = el("div", { class: "density" }, ...bins.map((n, i) => { const b = el("button", { type: "button", class: n ? "" : "empty", title: `${formatTime((i / DENSITY_BINS) * dur)}: ${n} lượt`, onclick: () => seekTo((i / DENSITY_BINS) * dur + 0.2) }); b.style.height = `${Math.max(4, (100 * n) / max)}%`; return b; }));
      $("ins-density").replaceChildren(el("div", {}, el("div", { class: "big" }, String(frames)), el("p", { class: "caption-sm" }, `khung có biển, ${dets.length} lượt phát hiện`)), chart, el("div", { class: "density-axis" }, el("span", {}, "0:00"), el("span", {}, formatTime(dur))));
    }
  }
}
async function loadHistory() {
  let jobs = []; try { jobs = await api("/api/jobs?limit=100"); } catch { return; }
  const list = $("history-list"); if (!list) return;
  list.replaceChildren(); setHidden("history-empty", jobs.length > 0);
  for (const job of jobs) {
    const btn = el("button", { class: "history-item", type: "button", title: displayName(job), onclick: () => { location.hash = `#/job/${job.id}`; } }, el("span", { class: "history-name" }, displayName(job)), el("span", { class: "history-sub" }, `${MODEL_LABEL[job.model_name] || job.model_name}, ${formatClock(job.created_at)}`), el("span", { class: `badge ${job.status}` }, STATUS_LABEL[job.status] || job.status));
    if (job.id === state.jobId) btn.setAttribute("aria-current", "true");
    list.append(el("li", {}, btn));
  }
}

/* ------------------------------------------------------------------ Player & Navigation Events */

function setupPlayer() {
  const video = $("result-video"), road = $("road"), sc = $("video-scrubber");
  if (video) {
    video.addEventListener("loadedmetadata", () => {
      if (Number.isFinite(video.duration) && video.duration > 0) state.duration = video.duration;
      if (video.videoWidth > 0) state.videoWidth = video.videoWidth;
      if (video.videoHeight > 0) state.videoHeight = video.videoHeight;
      applyVideoPlaybackRate(video, state.videoPlaybackRate); setVideoMuted(state.videoMuted);
      updateScrubberUI(video.currentTime || 0); drawMarkers(); renderInsights(); evaluateBufferReady();
    });
    video.addEventListener("play", () => sendPlaybackHeartbeat({ playing: true }));
    video.addEventListener("pause", () => sendPlaybackHeartbeat({ playing: false }));
    video.addEventListener("seeking", () => { if (state.programmaticSeek) { state.programmaticSeek = false; return; } if (!state.isScrubbing) seekTo(video.currentTime); });
    video.addEventListener("ratechange", () => {
      const r = video.playbackRate || 1.0;
      if (Math.abs(r - state.videoPlaybackRate) > 0.04) { state.videoPlaybackRate = r; state.userCustomVideoSpeed = true; updateVideoSpeedButtons(r); sendPlaybackHeartbeat({ playback_rate: r }); }
    });
    video.addEventListener("volumechange", () => { if (video.muted !== state.videoMuted) setVideoMuted(video.muted); });
    video.addEventListener("timeupdate", () => onVideoClockTick(video.currentTime || 0));
  }
  on("video-scrubber", "input", () => { state.isScrubbing = true; setText("current-time-text", formatTime((parseFloat(sc.value) / 100) * (state.duration || 0))); });
  on("video-scrubber", "change", () => { state.isScrubbing = false; seekTo((parseFloat(sc.value) / 100) * (state.duration || 0)); });
  on("road", "click", (e) => {
    const lane = road?.querySelector(".lane");
    if (lane && state.duration && e.clientX >= lane.getBoundingClientRect().left) seekTo(((e.clientX - lane.getBoundingClientRect().left) / lane.getBoundingClientRect().width) * state.duration);
  });
  on("cancel-job-btn", "click", async () => {
    if (!state.jobId) return;
    $("cancel-job-btn").disabled = true; setText("live-status-text", "Đang hủy phiên phân tích…");
    await fetch(`/api/jobs/${state.jobId}/cancel`, { method: "POST" }).catch(() => {});
  });
  on("live-audio-btn", "click", () => { unlockAudio(); updateLiveAudioBtn(!state.liveAudioEnabled); if (!state.liveAudioEnabled) interruptVoice(); });
  on("video-mute-btn", "click", () => setVideoMuted(!state.videoMuted));
  on("live-video-mute-btn", "click", () => setVideoMuted(!state.videoMuted));
  on("live-cutoff-btn", "click", () => { state.userCustomCutoff = true; updateCutoffBtn(!state.cutoffOnPass); });
  on("live-speed-select", "change", (e) => {
    state.voicePlaybackRate = Math.max(0.5, Math.min(2.0, Number(e.target.value) || 1.4)); state.userCustomSpeed = true;
    if (state.currentAudio) state.currentAudio.playbackRate = state.voicePlaybackRate;
  });
  on("video-speed-group", "click", (e) => { const b = e.target.closest(".video-speed-btn"); if (b) setVideoPlaybackRate(parseFloat(b.dataset.rate || "1.0"), true); });
}

function route() { const m = location.hash.match(/^#\/job\/(\d+)$/); if (m) showJobView(Number(m[1])); else showUploadView(); }
on("new-btn", "click", () => { location.hash = "#/"; });
window.addEventListener("hashchange", route);
setupUpload(); setupPlayer(); loadHealth(); route();
