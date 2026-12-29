'use strict';
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const imagePath = 'static/images/';
const options = all('#choices button');
function choose(index) {
  const [instruction, file, pick, place] = recordings.choices[index];
  options.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
  $('#scene img').src = imagePath + file;
  $('#scene img').alt = 'Camera frame with pick and place points for “' + instruction + '”.';
  [pick, place].forEach(([x, y], i) => {
    const ring = all('#scene i')[i];
    ring.style.left = (x + 0.5) / 256 * 100 + '%';
    ring.style.top = (y + 0.5) / 256 * 100 + '%';
  });
  $('#source').textContent = index ? 'Simulator mask centres on a LIBERO training frame.' :
    'Pointer predictions on the first frame of the π0.5 rollout.';
}
options.forEach((button, i) => button.addEventListener('click', () => choose(i)));
choose(0);
const play = $('#play');
const slider = $('#scrub');
const RATE = 20;
const last = +slider.max;
const clips = all('.pair video').map((video, i) => ({
  video, last: [147, 139][i], label: all('.pair figcaption span')[i]
}));
let playing = false;
let paused = false;
let ticket;
function label(step) {
  slider.value = step;
  slider.setAttribute('aria-valuetext', 'Step ' + step);
  clips.forEach(clip => { clip.label.textContent = 'Step ' + Math.min(step, clip.last); });
}
function seek(step) {
  clips.forEach(clip => { clip.video.currentTime = (Math.min(step, clip.last) + 0.5) / RATE; });
  label(step);
}
function pause() {
  playing = false;
  cancelAnimationFrame(ticket);
  clips.forEach(clip => clip.video.pause());
  play.textContent = 'Play';
}
function tick() {
  const video = clips[0].video;
  label(video.ended ? last : Math.min(last, Math.floor(video.currentTime * RATE + 0.01)));
  if (video.ended) return pause();
  ticket = requestAnimationFrame(tick);
}
async function start() {
  if (playing) return;
  if (+slider.value >= last) seek(0);
  const step = +slider.value;
  playing = true;
  play.textContent = 'Pause';
  try {
    await Promise.all(clips.filter(clip => step < clip.last).map(clip => clip.video.play()));
    if (playing) tick();
  } catch { pause(); }
}
play.addEventListener('click', () => { paused = playing; playing ? pause() : start(); });
slider.addEventListener('input', () => { paused = true; pause(); seek(+slider.value); });
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) pause();
    else if (!paused) start();
  }, { threshold: 0.6 }).observe($('.pair'));
}
const modal = $('dialog');
all('.zoom').forEach(button => button.addEventListener('click', () => {
  $('dialog div').replaceChildren(button.firstElementChild.cloneNode());
  modal.showModal();
  $('dialog div').scrollTo(0, 0);
}));
$('dialog button').onclick = () => modal.close();
modal.addEventListener('click', e => { if (e.target === modal) modal.close(); });
$('#copy').onclick = async function () {
  const code = $('pre code');
  let ok = false;
  try { await navigator.clipboard.writeText(code.textContent); ok = true; }
  catch {
    const selection = window.getSelection();
    selection.selectAllChildren(code);
    try { ok = document.execCommand('copy'); } catch {}
    if (ok) selection.removeAllRanges();
  }
  this.textContent = ok ? 'Copied' : 'Select and copy';
  setTimeout(() => { this.textContent = 'Copy'; }, 2500);
};
const sections = all('section[id]');
const tabs = new Map(all('nav a:not(.logo)').map(a => [a.hash.slice(1), a]));
let current;
let queued = false;
function track() {
  queued = false;
  const root = document.documentElement;
  const length = root.scrollHeight - innerHeight;
  $('#progress').style.transform = 'scaleX(' + (length > 0 ? Math.min(1, scrollY / length) : 0) + ')';
  const atEnd = length > 0 && scrollY >= length - 2;
  const passed = sections.filter(s => tabs.has(s.id) && s.getBoundingClientRect().top < innerHeight * 0.4);
  const next = atEnd ? tabs.get(sections.at(-1).id) : passed.length ? tabs.get(passed.at(-1).id) : undefined;
  if (next === current) return;
  current?.removeAttribute('aria-current');
  next?.setAttribute('aria-current', 'true');
  current = next;
  const bar = $('nav .wrap');
  if (bar.scrollWidth > bar.clientWidth) {
    bar.scrollLeft = next ? next.offsetLeft - (bar.clientWidth - next.offsetWidth) / 2 : 0;
  }
}
function queueTrack() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(track);
}
addEventListener('scroll', queueTrack, { passive: true });
addEventListener('resize', queueTrack);
track();
