(() => {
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
