(() => {
  'use strict';

  const report = window.APPLE_AUDIT;
  const byId = (id) => document.getElementById(id);
  if (!report || report.schema !== 1) {
    byId('load-error').hidden = false;
    return;
  }

  const models = { vis4: '可见光 4', vis6: '可见光 6', nir6: '可见光 4 + 近红外 2' };
  const categories = { green: '健康绿皮', red: '健康红皮', sunscald: '日灼', scab: '黑星病褐变' };
  const colors = { green: '#b7db81', red: '#f9aca6', sunscald: '#f4c270', scab: '#8dd6e6' };
  const state = { device: 'hyper', cap: '10', reference: 'vis6', category: 'all', focus: null, filter: 'all' };
  const canvas = byId('spectra');
  const chart = canvas.getContext('2d');
  const percent = (part, whole) => `${(100 * part / whole).toFixed(1)}%`;
  const signed = (number, places = 0) => `${number > 0 ? '+' : number < 0 ? '−' : ''}${Math.abs(number).toFixed(places)}`;

  function line(values, x, y, grid) {
    chart.beginPath();
    values.forEach((value, index) => {
      if (index === 0) chart.moveTo(x(grid[index]), y(value));
      else chart.lineTo(x(grid[index]), y(value));
    });
    chart.stroke();
  }

  function median(values) {
    const sorted = values.sort((first, second) => first - second);
    return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
  }

  function renderChart() {
    const { records, grid } = report.instruments[state.device];
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height || !chart) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    chart.setTransform(dpr, 0, 0, dpr, 0, 0);

    const active = records.filter((record) => state.category === 'all' || record.category === state.category);
    const focus = active.find((record) => record.id === state.focus);
    const maximum = Math.max(...records.map((record) => Math.max(...record.reflectance)));
    const minimum = Math.min(...records.map((record) => Math.min(...record.reflectance)));
    const range = maximum - minimum;
    const step = range > 0.6 ? 0.25 : range > 0.3 ? 0.1 : 0.05;
    const top = Math.ceil(maximum / step) * step;
    const bottom = Math.floor(Math.min(0, minimum) / step) * step;
    const pad = { top: 19, left: 41, right: 16, bottom: 26 };
    const x = (value) => pad.left + (value - grid[0]) / (grid.at(-1) - grid[0]) * (width - pad.left - pad.right);
    const y = (value) => height - pad.bottom - (value - bottom) / (top - bottom) * (height - pad.top - pad.bottom);

    chart.font = '10px Consolas, monospace';
    for (let tick = bottom; tick <= top + 1e-9; tick += step) {
      chart.strokeStyle = '#496252';
      chart.lineWidth = 1;
      chart.beginPath();
      chart.moveTo(pad.left, y(tick));
      chart.lineTo(width - pad.right, y(tick));
      chart.stroke();
      chart.fillStyle = '#c2d2c1';
      chart.textAlign = 'right';
      chart.fillText(`${Math.round(tick * 100)}%`, pad.left - 6, y(tick) + 3);
    }

    for (const tick of [440, 500, 550, 600, 650, 700, 750]) {
      chart.fillStyle = '#c2d2c1';
      chart.textAlign = 'center';
      chart.fillText(String(tick), x(tick), height - 10);
    }
    chart.fillStyle = '#c2d2c1';
    chart.textAlign = 'right';
    chart.fillText('nm', width - 3, height - 10);
    for (const band of report.bands.nir6.slice(-2)) {
      chart.fillStyle = '#8dd6e623';
      const left = x(band - report.half_width_nm);
      chart.fillRect(left, pad.top, x(band + report.half_width_nm) - left, height - pad.top - pad.bottom);
    }
    chart.fillStyle = '#95c9cc';
    chart.textAlign = 'center';
    chart.fillText('NIR', x(758), 11);

    for (const key of Object.keys(categories)) {
      const recordsInCategory = active.filter((record) => record.category === key);
      if (!recordsInCategory.length) continue;
      chart.strokeStyle = colors[key];
      chart.lineWidth = 0.8;
      chart.globalAlpha = focus ? 0.09 : 0.17;
      for (const record of recordsInCategory) line(record.reflectance, x, y, grid);
      chart.lineWidth = 2.1;
      chart.globalAlpha = focus ? 0.40 : 1;
      const middle = grid.map((_, index) => median(recordsInCategory.map((record) => record.reflectance[index])));
      line(middle, x, y, grid);
    }
    chart.globalAlpha = 1;
    if (focus) {
      chart.strokeStyle = '#fbfff5';
      chart.lineWidth = 3;
      line(focus.reflectance, x, y, grid);
    }
    for (const item of byId('legend').children) {
      item.hidden = state.category !== 'all' && item.dataset.category !== state.category;
    }
    byId('chart-note').textContent = focus
      ? `白线是 ${focus.id} 的实测曲线。阴影标记 745 和 770 nm 附近的近红外窗口。`
      : '粗线为类别中位数，细线为实测曲线，阴影为近红外窗口。';
    canvas.setAttribute('aria-label', focus
      ? `样本 ${focus.id} 的实测反射光谱`
      : `${state.device === 'hyper' ? '便携高光谱' : '点式分光'}的 ${active.length} 条实测反射光谱`);
  }

  function metric(name, count, total, cssClass) {
    return `<div class="metric ${cssClass}"><span>${name} <small>${count}/${total}</small></span><b>${percent(count, total)}</b>
      <progress aria-label="${name}" value="${count}" max="${total}"></progress></div>`;
  }

  function renderResults() {
    const data = report.instruments[state.device];
    const result = data.operating_points[state.cap];
    const pair = result.paired[state.reference];
    byId('sample-count').textContent = `留出 ${data.retained} 条 · ${data.groups} 个组 · 移除 ${data.raw_count - data.retained} 条重复或冲突记录`;
    byId('model-cards').innerHTML = Object.entries(models).map(([key, title]) => {
      const counts = result.models[key];
      return `<article class="model-card"><h3>${title}</h3><p class="bands">${report.bands[key].join(' · ')} nm</p>
        ${metric('褐变漏检', counts.fn, data.positive, 'miss')}
        ${metric('健康误判', counts.fp, data.negative, 'false-positive')}</article>`;
    }).join('');
    byId('delta').textContent = `${signed(pair.delta_fnr * 100, 1)} 个百分点`;
    byId('interval').textContent = `分组重采样 95% 区间 ${pair.interval.map((value) => signed(value * 100, 1)).join(' 至 ')} 个百分点 · ${pair.positive_groups} 个含褐变样本的组`;
    byId('rescued').textContent = pair.rescued;
    byId('harmed').textContent = pair.harmed;
    byId('extra-fp').textContent = signed(result.models.nir6.fp - result.models[state.reference].fp);
    byId('category-table').innerHTML = Object.entries(categories).map(([key, label]) => {
      const cells = Object.keys(models).map((model) => {
        const { errors, n } = result.models[model].by_category[key];
        return `<td>${errors}/${n}</td>`;
      }).join('');
      return `<tr><th scope="row">${label}</th>${cells}</tr>`;
    }).join('');
  }

  function predictionCell(prediction, record) {
    const wrong = prediction !== record.damaged;
    let text = prediction ? '报褐变' : '报健康';
    if (wrong) text = record.damaged ? '漏检' : '误判';
    return `<td class="${wrong ? 'bad' : ''}">${text}</td>`;
  }

  function renderSamples() {
    const { records } = report.instruments[state.device];
    const selected = records.filter((record) => {
      const classified = record.decisions.nir6[state.cap];
      switch (state.filter) {
        case 'changed': return record.decisions[state.reference][state.cap] !== classified;
        case 'missed': return record.damaged && !classified;
        case 'false': return !record.damaged && classified;
        default: return true;
      }
    });
    byId('table-count').textContent = `显示 ${selected.length}/${records.length} 条，点样本编号查看光谱。`;
    byId('sample-table').innerHTML = selected.map((record) => `<tr><td>
      <button class="sample-button" data-id="${record.id}">${record.id}</button></td>
      <td>${categories[record.category]}</td><td>${record.fold}</td>
      ${predictionCell(record.decisions[state.reference][state.cap], record)}
      ${predictionCell(record.decisions.nir6[state.cap], record)}</tr>`).join('')
      || '<tr><td colspan="5">当前筛选没有匹配的留出区域。</td></tr>';
  }

  function render() {
    renderChart();
    renderResults();
    renderSamples();
  }

  byId('cap').replaceChildren(...report.caps.map((cap) => new Option(`${cap}%`, String(cap))));
  byId('cap').value = state.cap;
  document.querySelector('.controls fieldset').addEventListener('change', (event) => {
    state.device = event.target.value;
    state.focus = null;
    render();
  });
  byId('cap').addEventListener('change', (event) => {
    state.cap = event.target.value;
    renderResults();
    renderSamples();
  });
  byId('reference').addEventListener('change', (event) => {
    state.reference = event.target.value;
    renderResults();
    renderSamples();
  });
  byId('filter').addEventListener('change', (event) => {
    state.filter = event.target.value;
    renderSamples();
  });
  byId('sample').addEventListener('change', (event) => {
    state.category = event.target.value;
    state.focus = null;
    renderChart();
  });
  byId('sample-table').addEventListener('click', (event) => {
    const button = event.target.closest('button[data-id]');
    if (!button) return;
    const sample = report.instruments[state.device].records.find((record) => record.id === button.dataset.id);
    state.category = sample.category;
    state.focus = sample.id;
    byId('sample').value = state.category;
    renderChart();
    byId('sample').focus({ preventScroll: true });
    canvas.scrollIntoView({ block: 'center' });
  });
  new ResizeObserver(renderChart).observe(canvas.parentElement);
  render();
})();
