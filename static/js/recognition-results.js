(() => {
    const kindLabels = Object.freeze({ plate: '车牌', helmet: '头盔', flow: '流量' });
    const htmlEntities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

    function escapeHtml(value) {
        return String(value).replace(/[&<>"']/g, character => htmlEntities[character]);
    }

    function formatConfidence(result, { scoreIsPercent = false } = {}) {
        const hasConfidence = Object.hasOwn(result, 'confidence');
        const value = hasConfidence ? result.confidence : result.score;
        if (!Number.isFinite(value)) return '';

        const isPercent = !hasConfidence && scoreIsPercent;
        return Math.round(isPercent ? value : value * 100) + '%';
    }

    function flowCounts(data, totals) {
        const people = data?.people_count ?? totals?.people_count ?? totals?.person;
        const vehicles = data?.vehicle_count ?? totals?.vehicle_count ?? totals?.vehicle;
        return people == null && vehicles == null ? null : { people, vehicles };
    }

    window.RecognitionResults = Object.freeze({ kindLabels, escapeHtml, formatConfidence, flowCounts });
})();
