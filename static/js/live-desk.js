(() => {
  const root = document.querySelector('#monitor');
  if (!root) return;
  const $ = (id) => document.getElementById(id);
  const layout = $('monitor-layout');
  const grid = $('monitor-grid');
  const devices = $('device-list');
  const queue = $('monitor-queue');
  const state = { cameras: [], selected: Number(new URLSearchParams(location.search).get('camera')) || null, mode: 'single', annotated: false, audio: false, known: null, worker: false };
  const cards = new Map();
  const active = (camera) => camera.status === 'live' && camera.frame_url && state.worker;
  const text = (tag, value, cls) => {
    const el = document.createElement(tag);
    el.textContent = value;
    if (cls) el.className = cls;
    return el;
  };
  function localUrl(value) {
    try {
      const url = new URL(value, location.origin);
      return url.origin === location.origin && /^https?:$/.test(url.protocol) ? url : null;
    } catch { return null; }
  }
  const labels = { live: '实时', connecting: '连接中', failed: '文件读取失败', offline: '取流中断', ended: '素材已结束', unavailable: '分析服务离线' };
  let loaded = false;
  let deviceListKey = null;
  function render() {
    if (loaded && !state.cameras.some(c => c.id === state.selected)) {
      state.selected = (state.cameras.find(active) || state.cameras[0])?.id ?? null;
    }
    $('monitor-count').textContent = `${state.cameras.filter(active).length} / ${state.cameras.length} 在线`;
    const wanted = state.mode === 'grid' ? state.cameras : state.cameras.filter(c => c.id === state.selected);
    const currentKey = JSON.stringify([state.selected, state.cameras.map(c => [c.id, c.name, c.status])]);
    if (currentKey !== deviceListKey) {
      deviceListKey = currentKey;
      const focusId = devices.contains(document.activeElement) && document.activeElement.dataset.deviceId;
      devices.replaceChildren(...state.cameras.map(c => {
      const button = text('button', '', 'monitor-device');
      button.dataset.deviceId = c.id;
      button.type = 'button';
      button.setAttribute('aria-current', c.id === state.selected);
      button.append(text('strong', c.name), text('span', labels[c.status] || '未连接', 'monitor-device-status'));
      button.onclick = () => { state.selected = c.id; if (state.mode !== 'single') setLayout('single'); else render(); };
      return button;
      }));
      if (focusId) devices.querySelector(`[data-device-id="${Number(focusId)}"]`)?.focus({preventScroll: true});
    }
    const ids = new Set(wanted.map(c => c.id));
    for (const [id, card] of cards) if (!ids.has(id)) { card.node.remove(); cards.delete(id); }
    for (const c of wanted) {
      let card = cards.get(c.id);
      if (!card) {
        const node = text('article', '', 'camera-card');
        const image = document.createElement('img');
        image.alt = '设备现场画面';
        image.hidden = true;
        const title = text('strong', '');
        const status = text('span', '', 'camera-status');
        const empty = text('p', '', 'camera-placeholder');
        const head = text('header', '', 'camera-card-header');
        const picture = text('div', '', 'camera-picture');
        picture.append(image, empty);
        head.append(title, status);
        node.append(picture, head);
        card = { node, image, title, status, empty, seq: null, loading: null };
        cards.set(c.id, card);
        grid.append(node);
      }
      card.title.textContent = c.name;
      card.status.textContent = labels[c.status] || '未连接';
      card.empty.textContent = c.status === 'ended' ? '文件源已结束，不再显示为实时画面。' : '暂无实时画面';
      if (!active(c)) {
        card.seq = null;
        card.loading = null;
        card.image.hidden = true;
        card.image.removeAttribute('src');
        card.empty.hidden = false;
        continue;
      }
      const url = localUrl(c.frame_url);
      const seq = `${c.frame_version}:${state.annotated}`;
      if (url && card.seq !== seq && card.loading !== seq) {
        url.searchParams.set('annotated', state.annotated ? '1' : '0');
        url.searchParams.set('v', c.frame_version || Date.now());
        card.loading = seq;
        const next = new Image();
        next.onload = () => {
          if (card.loading !== seq) return;
          card.loading = null;
          card.seq = seq;
          card.image.src = next.src;
          card.image.hidden = false;
          card.empty.hidden = true;
        };
        next.onerror = () => {
          if (card.loading !== seq) return;
          card.loading = null;
          card.image.hidden = true;
          card.empty.hidden = false;
        };
        next.src = url.toString();
      }
    }
    if (loaded && !state.cameras.length) {
      $('monitor-empty-title').textContent = '还没有启用的设备';
      $('monitor-empty-text').textContent = '接入摄像头或在设置中启用已有设备，即可在这里查看画面。';
      if ($('add-device')) $('add-device').hidden = false;
    }
    layout.classList.toggle('devices-empty', loaded && !state.cameras.length);
    $('monitor-empty').hidden = Boolean(wanted.length);
    $('monitor-actions').hidden = !wanted.length;
    grid.hidden = !wanted.length;
  }
  function setLayout(mode) {
    state.mode = mode;
    grid.dataset.layout = mode;
    root.querySelectorAll('button[data-layout]').forEach(b => b.setAttribute('aria-pressed', b.dataset.layout === mode));
    render();
  }
  function renderQueue(events) {
    queue.replaceChildren(...(events.length ? events.map(e => {
      const url = localUrl(e.url);
      const row = text(url ? 'a' : 'article', '', 'monitor-incident');
      if (url) row.href = url;
      row.append(text('strong', e.title), text('small', `${e.camera || '未知设备'} · ${e.time || '时间未知'}`));
      return row;
    }) : [text('p', '暂无待关注事件', 'monitor-list-empty')]));
  }
  const toggle = (id, attrs) => { const el = $(id); if (el) for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v); };
  const collapse = (hidden) => {
    layout.classList.toggle('devices-collapsed', hidden);
    $('expand-devices').hidden = !hidden;
    toggle('toggle-devices', { 'aria-expanded': !hidden });
  };
  $('toggle-devices').onclick = () => collapse(true);
  $('expand-devices').onclick = () => collapse(false);
  $('toggle-overlay').onclick = () => { state.annotated = !state.annotated; toggle('toggle-overlay', { 'aria-pressed': state.annotated }); render(); };
  $('toggle-fullscreen').onclick = async () => {
    try { if (document.fullscreenElement) await document.exitFullscreen(); else await grid.closest('.monitor-stage').requestFullscreen(); } catch { /* Fullscreen is browser-dependent. */ }
  };
  let alarm;
  $('toggle-audio').onclick = async () => {
    state.audio = !state.audio;
    toggle('toggle-audio', { 'aria-pressed': state.audio });
    $('toggle-audio').querySelector('span').textContent = state.audio ? '提示音开' : '静音';
    if (!state.audio) { alarm?.pause(); return; }
    try {
      const data = await (await fetch(root.dataset.soundUrl)).json();
      const url = data.url && localUrl(data.url);
      if (url) alarm = new Audio(url);
    } catch { /* Sound is supplementary. */ }
  };
  root.querySelectorAll('button[data-layout]').forEach(b => b.onclick = () => setLayout(b.dataset.layout));
  root.querySelectorAll('button[data-tab]').forEach(b => b.onclick = () => {
    layout.dataset.tab = b.dataset.tab;
    root.querySelectorAll('button[data-tab]').forEach(tab => tab.setAttribute('aria-pressed', tab === b));
  });
  async function poll() {
    try {
      const response = await fetch(root.dataset.statusUrl, { cache: 'no-store' });
      if (!response.ok) throw new Error(response.status);
      const data = await response.json();
      loaded = true;
      state.worker = data.worker_online;
      state.cameras = data.cameras;
      $('worker-status').textContent = state.worker ? '分析服务运行中' : '分析服务未连接';
      $('worker-dot').dataset.state = state.worker ? 'online' : 'error';
      const events = data.events;
      renderQueue(events);
      root.querySelectorAll('[data-pending-count]').forEach(el => { el.textContent = data.pending_count; el.hidden = !data.pending_count; });
      const next = new Set(events.map(e => e.id));
      if (state.audio && alarm && state.known && [...next].some(id => !state.known.has(id))) {
        alarm.currentTime = 0;
        alarm.play().catch(() => {});
      }
      state.known = next;
      render();
    } catch {
      state.worker = false;
      state.cameras = state.cameras.map(c => ({...c, status: 'unavailable'}));
      $('worker-status').textContent = '连接中断，正在重试';
      $('worker-dot').dataset.state = 'error';
      render();
    } finally { setTimeout(poll, document.hidden ? 4500 : 800); }
  }
  setLayout('single');
  poll();
})();
