const el = (id) => document.getElementById(id);
const statusEl = el('status');
const outputEl = el('output');
const submitBtn = el('submitBtn');
const downloadBtn = el('downloadBtn');

let lastJSON = null;

function setStatus(text) {
  statusEl.textContent = text;
}

function setBusy(busy) {
  submitBtn.disabled = busy;
}

function renderJSON(obj) {
  outputEl.textContent = JSON.stringify(obj, null, 2);
}

async function upload() {
  const file = el('video').files[0];
  const apiUrl = '/anpr';
  const saveVideo = el('saveVideo').checked;
  const saveCrops = el('saveCrops').checked;

  if (!file) {
    setStatus('Select a video file.');
    return;
  }
  // apiUrl is fixed to same-origin /anpr

  const fd = new FormData();
  fd.append('video', file);
  fd.append('save_video', String(saveVideo));
  fd.append('save_crops', String(saveCrops));
  // Use backend defaults for thresholds

  setBusy(true);
  setStatus('Uploading and processing…');
  renderJSON({});
  downloadBtn.disabled = true;

  try {
    const resp = await fetch(apiUrl, { method: 'POST', body: fd });
    const isJSON = (resp.headers.get('content-type') || '').includes('application/json');
    if (!resp.ok) {
      const txt = isJSON ? JSON.stringify(await resp.json()) : await resp.text();
      throw new Error(`HTTP ${resp.status}: ${txt}`);
    }
    const data = await resp.json();
    lastJSON = data;
    renderJSON(data);
    setStatus('Done.');
    downloadBtn.disabled = false;
  } catch (err) {
    lastJSON = null;
    renderJSON({ error: String(err) });
    setStatus('Failed.');
  } finally {
    setBusy(false);
  }
}

function downloadJSON() {
  if (!lastJSON) return;
  const blob = new Blob([JSON.stringify(lastJSON, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'detections.json';
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function clearAll() {
  lastJSON = null;
  renderJSON({});
  setStatus('');
  downloadBtn.disabled = true;
}

submitBtn.addEventListener('click', upload);
downloadBtn.addEventListener('click', downloadJSON);
el('clearBtn').addEventListener('click', clearAll);
