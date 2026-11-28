(() => {
  const images = document.querySelector('[data-image-compare]');
  if (images) {
    const controls = document.querySelector('[data-image-controls]');
    controls.hidden = false;
    const buttons = [...controls.querySelectorAll('[data-layer]')];
    const setLayer = (layer) => {
      for (const item of images.querySelectorAll('[data-figure]')) item.hidden = item.dataset.figure !== layer;
      for (const item of buttons) item.setAttribute('aria-pressed', item.dataset.layer === layer);
    };
    for (const item of buttons) item.onclick = () => setLayer(item.dataset.layer);
    setLayer('annotated');
  }
  const video = document.querySelector('[data-material-video]');
  if (video) {
    const fallback = () => {
      video.hidden = true;
      document.querySelector('[data-video-fallback]').hidden = false;
      for (const item of document.querySelectorAll('[data-seek]')) item.disabled = true;
    };
    video.addEventListener('error', fallback);
    video.querySelector('source').addEventListener('error', fallback);
    if (video.error || video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) fallback();
    document.getElementById('video-tab').addEventListener('hide.bs.tab', () => video.pause());
    const jump = (second) => {
      if (Number.isFinite(second) && Number.isFinite(video.duration)) {
        video.currentTime = Math.min(second, video.duration);
        video.scrollIntoView({block: 'nearest'});
      }
    };
    for (const item of document.querySelectorAll('[data-seek]')) item.onclick = () => {
      const second = Number(item.dataset.seek);
      if (video.readyState) jump(second);
      else video.addEventListener('loadedmetadata', () => jump(second), {once: true});
    };
  }
  const panel = document.querySelector('[data-material-status]');
  if (!panel) return;
  const message = panel.querySelector('[data-material-message]');
  const bar = panel.querySelector('[data-material-progress]');
  let delay = 1500;
  async function refresh() {
    try {
      const response = await fetch(panel.dataset.materialStatus, {
        cache: 'no-store', headers: {Accept: 'application/json'},
      });
      if (response.redirected || [401, 403, 404].includes(response.status)) {
        message.textContent = '无法查看此任务，请重新登录或返回任务列表。';
        return;
      }
      if (!response.ok) throw new Error('Progress unavailable');
      const data = await response.json();
      if (['completed', 'failed'].includes(data.state)) {
        window.location.reload();
        return;
      }
      const label = data.state === 'queued' ? '等待分析' : '正在分析';
      const position = data.position_seconds == null ? '' : ` · ${data.position_seconds} 秒`;
      message.textContent = `${label} · 已处理 ${data.frames} 帧${position}`;
      if (data.percent == null) bar.removeAttribute('value');
      else bar.value = data.percent;
      delay = 1500;
    } catch {
      message.textContent = '暂时无法获取进度，正在重试。';
      delay = Math.min(delay * 2, 15000);
    }
    window.setTimeout(refresh, delay);
  }
  window.setTimeout(refresh, delay);
})();
