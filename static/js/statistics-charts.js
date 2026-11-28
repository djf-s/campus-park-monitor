(() => {
    const data = JSON.parse(document.getElementById('statistics-data').textContent);
    const charts = {};
    const colors = [
        '#0d6efd', '#6610f2', '#6f42c1', '#d63384', '#dc3545',
        '#fd7e14', '#ffc107', '#198754', '#20c997', '#0dcaf0',
    ];

    Chart.defaults.font.family = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif";
    Chart.defaults.color = '#6c757d';

    const line = (label, borderColor, backgroundColor) => ({
        label, borderColor, backgroundColor, borderWidth: 2, tension: 0.4, fill: true,
    });
    const lineOptions = {
        interaction: { mode: 'index', intersect: false },
        scales: { y: { beginAtZero: true }, x: { grid: { display: false } } },
    };
    const noLegend = { legend: { display: false } };
    const doughnut = (backgroundColor, position) => ({
        type: 'doughnut',
        datasets: [{ backgroundColor, borderWidth: 0, hoverOffset: 4 }],
        options: { cutout: '70%', plugins: { legend: { position, labels: { usePointStyle: true } } } },
    });
    const configs = {
        dailyChart: {
            type: 'line',
            datasets: [line('车牌识别记录数', '#0d6efd', 'rgba(13, 110, 253, 0.10)')],
            options: { ...lineOptions, plugins: noLegend },
        },
        colorChart: doughnut(colors, 'right'),
        plateChart: {
            type: 'bar',
            datasets: [{ label: '车牌记录数', backgroundColor: '#198754', borderRadius: 4, barPercentage: 0.6 }],
            options: { ...lineOptions, plugins: noLegend },
        },
        flowChart: {
            type: 'line',
            datasets: [
                line('行人轨迹数', '#dc3545', 'rgba(220, 53, 69, 0.05)'),
                line('车辆轨迹数', '#0d6efd', 'rgba(13, 110, 253, 0.05)'),
            ],
            options: lineOptions,
        },
        parkingTrendChart: {
            type: 'line',
            datasets: [
                line('已用 (平均)', '#dc3545', 'rgba(220, 53, 69, 0.10)'),
                line('剩余 (平均)', '#198754', 'rgba(25, 135, 84, 0.10)'),
            ],
            options: lineOptions,
        },
        parkingDistChart: doughnut(['#dc3545', '#198754'], 'bottom'),
    };

    for (const [id, { labels, values }] of Object.entries(data)) {
        const { type, datasets, options } = configs[id];
        charts[id] = new Chart(document.getElementById(id), {
            type,
            data: {
                labels,
                datasets: datasets.map((dataset, index) => ({ ...dataset, data: values[index] })),
            },
            options,
        });
    }
    document.querySelectorAll('[data-download-chart]').forEach(button => {
        button.addEventListener('click', () => {
            const id = button.dataset.downloadChart;
            const link = document.createElement('a');
            link.download = id + '.png';
            link.href = charts[id].toBase64Image();
            link.click();
        });
    });
})();
