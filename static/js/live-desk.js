(() => {
    const root = document.getElementById('monitor');
    if (!root) return;

    const $ = (id) => document.getElementById(id);
    const grid = $('videoGrid');
    const layout = $('layoutSelect');
    const exportButton = $('export-frame');
    const overlayButton = $('toggle-overlay');
    const cards = new Map();
    const resultKeys = new Map();
    const statusLabels = {
        connecting: '连接中', live: '实时', offline: '连接中断',
        ended: '视频已结束', failed: '读取失败', unavailable: '识别服务离线',
    };
    const helmetLabels = {no_helmet: '未戴头盔', wearing_helmet: '已戴头盔', unknown: '待判定'};
    let cameras = [];
    let selected = Number(new URLSearchParams(location.search).get('camera')) || null;
    let loaded = false;
    let connected = false;
    let workerOnline = false;
    let split = selected ? 1 : 4;
    let previousSplit = 4;
    let annotated = true;
    let audioEnabled = false;
    let alarm;
    let knownEvents;

    function text(tag, value, className) {
        const element = document.createElement(tag);
        element.textContent = value;
        if (className) element.className = className;
        return element;
    }

    function localUrl(value) {
        if (!value) return null;
        try {
            const url = new URL(value, location.href);
            return url.origin === location.origin && ['https:', 'http:'].includes(url.protocol) ? url : null;
        } catch {
            return null;
        }
    }

    function selectCamera(id) {
        selected = id;
        renderCameras();
    }

    function setSplit(value) {
        if (value !== 1) previousSplit = value;
        split = value;
        renderCameras();
    }

    function cardLink(icon, label) {
        const link = text('a', '', 'btn btn-sm');
        link.append(text('i', '', 'bi ' + icon), text('span', label, 'visually-hidden'));
        link.title = label;
        link.hidden = true;
        return link;
    }

    function createCard(camera) {
        const node = text('article', '', 'camera-card');
        const head = text('header', '', 'camera-card-header');
        const badge = text('span', '', 'cam-badge');
        const title = text('button', '', 'btn btn-sm camera-card-title text-truncate');
        title.type = 'button';
        title.onclick = () => selectCamera(camera.id);
        const edit = cardLink('bi-sliders', '画面参数与设备设置');
        const parking = cardLink('bi-p-square', '车位管理');
        const zoom = text('button', '', 'btn btn-sm');
        zoom.type = 'button';
        zoom.onclick = () => {
            selected = camera.id;
            setSplit(split === 1 ? previousSplit : 1);
        };
        head.append(badge, title, text('span', '', 'camera-status'), parking, edit, zoom);
        const picture = text('div', '', 'camera-picture');
        const image = document.createElement('img');
        image.hidden = true;
        const empty = text('p', '暂无实时画面', 'monitor-message');
        picture.append(image, empty);
        node.append(head, picture);
        return {node, badge, title, status: head.querySelector('.camera-status'), edit, parking, zoom, image, empty};
    }

    function setLink(link, value, label) {
        const url = localUrl(value);
        link.hidden = !url;
        if (url) link.href = url.href;
        else link.removeAttribute('href');
        if (label) {
            link.title = label;
            link.setAttribute('aria-label', label);
        }
    }

    function clearFrame(card) {
        card.controller?.abort();
        card.controller = null;
        card.key = null;
        if (card.image.hasAttribute('src')) URL.revokeObjectURL(card.image.src);
        card.image.removeAttribute('src');
        card.image.hidden = true;
        card.empty.hidden = false;
        if (cards.get(selected) === card) exportButton.disabled = true;
    }

    async function loadFrame(camera, card) {
        const url = localUrl(camera.frame_url);
        if (!url || !camera.frame_version || camera.status !== 'live' || !workerOnline) {
            clearFrame(card);
            return;
        }
        const key = camera.frame_version + ':' + annotated;
        if (card.key === key || card.controller) return;
        const controller = new AbortController();
        card.controller = controller;
        url.searchParams.set('annotated', annotated ? '1' : '0');
        url.searchParams.set('v', camera.frame_version);
        try {
            const response = await fetch(url, {
                cache: 'no-store', signal: AbortSignal.any([controller.signal, AbortSignal.timeout(4000)]),
            });
            if (!response.ok || !response.headers.get('content-type')?.startsWith('image/jpeg')) {
                throw new Error('Invalid frame');
            }
            const source = URL.createObjectURL(await response.blob());
            const image = new Image();
            image.src = source;
            try {
                await image.decode();
            } catch (error) {
                URL.revokeObjectURL(source);
                throw error;
            }
            if (controller.signal.aborted) {
                URL.revokeObjectURL(source);
                return;
            }
            if (card.image.hasAttribute('src')) URL.revokeObjectURL(card.image.src);
            card.image.src = source;
            card.image.hidden = false;
            card.empty.hidden = true;
            card.key = key;
            if (selected === camera.id) exportButton.disabled = false;
        } catch {
            if (!controller.signal.aborted) clearFrame(card);
        } finally {
            if (card.controller === controller) card.controller = null;
        }
    }

    function refreshContainer(id, data, render) {
        const key = JSON.stringify(data);
        if (resultKeys.get(id) === key) return;
        resultKeys.set(id, key);
        $(id).replaceChildren(...render());
    }

    function renderCameras() {
        if (loaded && !cameras.some(camera => camera.id === selected)) {
            selected = (cameras.find(camera => camera.status === 'live') || cameras[0])?.id ?? null;
        }
        refreshContainer('device-list', [loaded, connected, selected, cameras.map(c => [c.id, c.name, c.status, c.source_label])], () => {
            if (!cameras.length) {
                return [text('p', !connected ? '等待设备状态' : '暂无启用的设备', 'monitor-message mb-0')];
            }
            return cameras.map(camera => {
                const button = text('button', '', 'list-group-item list-group-item-action');
                button.type = 'button';
                button.dataset.cameraId = camera.id;
                button.setAttribute('aria-current', camera.id === selected);
                button.append(text('span', camera.name, 'd-block'),
                    text('small', [camera.source_label, statusLabels[camera.status]].filter(Boolean).join(' · '), 'camera-device-status'));
                button.onclick = () => {
                    selectCamera(camera.id);
                    $('device-list').querySelector('[aria-current="true"]')?.focus({preventScroll: true});
                };
                return button;
            });
        });

        const selectedIndex = Math.max(0, cameras.findIndex(camera => camera.id === selected));
        const start = Math.floor(selectedIndex / split) * split;
        const visible = cameras.slice(start, start + split);
        const visibleIds = new Set(visible.map(camera => camera.id));
        for (const [id, card] of cards) {
            if (!visibleIds.has(id)) {
                clearFrame(card);
                card.node.remove();
                cards.delete(id);
            }
        }
        layout.value = String(split);
        grid.dataset.columns = String(Math.sqrt(split));
        $('grid-pages').hidden = cameras.length <= split;
        $('previous-page').disabled = start === 0;
        $('next-page').disabled = start + split >= cameras.length;
        exportButton.disabled = cards.get(selected)?.image.hidden !== false;

        if (!loaded) return;
        const slots = [];
        for (const [index, camera] of visible.entries()) {
            if (!cards.has(camera.id)) cards.set(camera.id, createCard(camera));
            const card = cards.get(camera.id);
            card.badge.textContent = 'CAM ' + (start + index + 1);
            card.title.textContent = camera.name;
            card.title.title = camera.name;
            card.title.setAttribute('aria-pressed', camera.id === selected);
            card.status.textContent = statusLabels[camera.status] || '未连接';
            card.image.alt = camera.name + '的现场画面';
            card.empty.textContent = card.status.textContent;
            card.node.classList.toggle('player-selected', camera.id === selected);
            setLink(card.edit, camera.edit_url);
            setLink(card.parking, camera.parking_url, camera.parking_name || '车位管理');
            const zoomLabel = split === 1 ? '还原分屏' : '单屏放大';
            if (card.zoom.title !== zoomLabel) {
                card.zoom.title = zoomLabel;
                card.zoom.setAttribute('aria-label', zoomLabel);
                card.zoom.replaceChildren(text('i', '', split === 1 ? 'bi bi-zoom-out' : 'bi bi-zoom-in'));
            }
            slots.push(card.node);
            loadFrame(camera, card);
        }
        for (let i = visible.length; i < split; i++) {
            const empty = grid.querySelector('[data-slot="' + i + '"]') || text('div', '', 'camera-card camera-picture');
            empty.dataset.slot = i;
            empty.textContent = i === 0 ? '暂无启用的设备' : '';
            if (i > 0) empty.setAttribute('aria-hidden', 'true');
            slots.push(empty);
        }
        if (grid.children.length !== slots.length || slots.some((node, index) => grid.children[index] !== node)) {
            grid.replaceChildren(...slots);
        }
    }

    function renderResults(events) {
        const liveCameras = cameras.filter(camera => camera.status === 'live');
        const flows = liveCameras.filter(c => Number.isInteger(c.counts?.person) && Number.isInteger(c.counts?.vehicle));
        refreshContainer('statsPanel', flows.map(c => [c.name, c.counts]), () =>
            flows.length ? flows.map(c => {
                const line = text('p', '', 'monitor-result-row');
                line.append(text('strong', c.name), text('small', '人流 ' + c.counts.person + ' · 车流 ' + c.counts.vehicle));
                return line;
            }) : [text('p', '暂无有效流量数据', 'monitor-message')]);

        const detections = liveCameras.flatMap(camera =>
            (camera.detections || []).map(detection => ({...detection, camera: camera.name})));
        for (const [kind, id, empty] of [
            ['plate', 'plate-results', '当前画面暂无车牌结果'],
            ['helmet', 'helmet-results', '当前画面暂无头盔结果'],
        ]) {
            const rows = detections.filter(item => item.kind === kind);
            refreshContainer(id, rows, () => rows.length ? rows.map(item => {
                const line = text('p', '', 'monitor-result-row');
                const label = kind === 'helmet' ? helmetLabels[item.label] || '待判定' : item.label;
                const score = Number.isFinite(item.confidence) ? ' · ' + Math.round(item.confidence * 100) + '%' : '';
                line.append(text('strong', label), text('small', item.camera + score));
                return line;
            }) : [text('p', empty, 'monitor-message')]);
        }
        if (!events) return;
        refreshContainer('monitor-queue', events, () => events.length ? events.map(event => {
            const line = text('div', '', 'monitor-result-row');
            const detail = localUrl(event.url);
            const label = [event.title, event.plate].filter(Boolean).join(' · ');
            const link = text(detail ? 'a' : 'strong', label, 'link-light');
            if (detail) link.href = detail.href;
            line.append(link, text('small', [event.camera, event.time, event.status].filter(Boolean).join(' · ')));
            return line;
        }) : [text('p', '暂无待关注事件', 'monitor-message')]);
    }

    function goToPage(direction) {
        const index = cameras.findIndex(camera => camera.id === selected);
        const target = cameras[(Math.floor(index / split) + direction) * split];
        if (target) selectCamera(target.id);
    }

    layout.onchange = () => setSplit(Number(layout.value));
    $('previous-page').onclick = () => goToPage(-1);
    $('next-page').onclick = () => goToPage(1);
    $('toggle-devices').onclick = (event) => {
        const sidebar = $('sidebarPane');
        sidebar.hidden = !sidebar.hidden;
        event.currentTarget.setAttribute('aria-expanded', String(!sidebar.hidden));
    };
    overlayButton.onclick = () => {
        annotated = !annotated;
        overlayButton.setAttribute('aria-pressed', String(annotated));
        overlayButton.classList.toggle('active', annotated);
        for (const card of cards.values()) clearFrame(card);
        renderCameras();
    };
    $('toggle-fullscreen').onclick = async () => {
        try {
            if (document.fullscreenElement) await document.exitFullscreen();
            else await root.requestFullscreen();
        } catch { /* Fullscreen may be disabled by the browser. */ }
    };
    exportButton.onclick = () => {
        const card = cards.get(selected);
        if (!card || card.image.hidden) return;
        const link = document.createElement('a');
        link.href = card.image.src;
        link.download = 'camera-' + selected + '-' + Date.now() + '.jpg';
        link.click();
    };
    $('toggle-audio').onclick = async (event) => {
        audioEnabled = !audioEnabled;
        const button = event.currentTarget;
        button.setAttribute('aria-pressed', String(audioEnabled));
        button.querySelector('span').textContent = audioEnabled ? '提示音开启' : '提示音关闭';
        button.querySelector('i').className = audioEnabled ? 'bi bi-volume-up' : 'bi bi-volume-mute';
        if (!audioEnabled) { alarm?.pause(); return; }
        if (alarm) return;
        try {
            const response = await fetch(root.dataset.soundUrl);
            if (!response.ok) return;
            const url = localUrl((await response.json()).url);
            if (url) alarm = new Audio(url.href);
        } catch { /* The pending list remains available if audio cannot load. */ }
    };

    const sourceForm = $('source-form');
    if (sourceForm) sourceForm.onsubmit = async (event) => {
        event.preventDefault();
        const field = $('sourceInput');
        const source = field.value.trim();
        if (!source) { field.focus(); return; }
        const submit = sourceForm.querySelector('button[type="submit"]');
        const message = $('source-message');
        submit.disabled = true;
        field.readOnly = true;
        message.hidden = false;
        message.dataset.error = 'false';
        message.textContent = '正在接入设备';
        try {
            const response = await fetch(sourceForm.action, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRFToken': sourceForm.elements.csrfmiddlewaretoken.value,
                },
                body: JSON.stringify({source}),
            });
            const data = await response.json();
            if (!response.ok || data.status !== 'success') throw new Error(data.message || '接入失败');
            selected = data.camera_id;
            field.value = '';
            message.textContent = '已接入，等待识别进程连接';
        } catch (error) {
            message.dataset.error = 'true';
            message.textContent = error instanceof SyntaxError ? '接入失败，请刷新后重试' : error.message;
        } finally {
            submit.disabled = false;
            field.readOnly = false;
        }
    };

    const panel = ['plates', 'flow', 'helmet'].includes(root.dataset.panel) && $('panel-' + root.dataset.panel);
    if (panel) {
        panel.focus({preventScroll: true});
        panel.scrollIntoView({block: 'nearest'});
    }

    async function poll() {
        try {
            const response = await fetch(root.dataset.statusUrl, {cache: 'no-store', signal: AbortSignal.timeout(4000)});
            if (!response.ok) throw new Error('Status unavailable');
            const data = await response.json();
            cameras = data.cameras;
            workerOnline = data.worker_online;
            loaded = true;
            connected = true;
            const pending = $('pending-count');
            pending.textContent = data.pending_count;
            pending.hidden = !data.pending_count;
            renderResults(data.events);
            if (audioEnabled && alarm && knownEvents && data.events.some(event => !knownEvents.has(event.id))) {
                alarm.currentTime = 0;
                alarm.play().catch(() => {});
            }
            knownEvents = new Set(data.events.map(event => event.id));
        } catch {
            connected = false;
            workerOnline = false;
            cameras = cameras.map(camera => ({...camera, status: 'unavailable'}));
            renderResults();
        } finally {
            const status = $('worker-status');
            status.dataset.online = String(workerOnline);
            status.textContent = !connected ? '连接中断，正在重试' : workerOnline ? '实时识别运行中' : '实时识别服务未连接';
            $('monitor-count').textContent = loaded ? cameras.filter(c => c.status === 'live').length + ' / ' + cameras.length + ' 在线' : '';
            renderCameras();
            setTimeout(poll, document.hidden ? 4500 : 800);
        }
    }

    renderCameras();
    poll();
})();
