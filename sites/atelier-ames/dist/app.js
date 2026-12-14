(() => {
  'use strict';

  const data = window.AMES_DATA;
  const byId = (id) => document.getElementById(id);
  if (!data?.cases?.length) {
    byId('app-error').hidden = false;
    return;
  }

  const integer = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 0 });
  const format = (number) => integer.format(number);
  const money = (number) => `${format(number)} $`;
  const signed = (number, unit) => {
    const rounded = Math.round(number);
    const sign = rounded > 0 ? '+' : rounded < 0 ? '−' : '';
    return `${sign}${format(Math.abs(rounded))} ${unit}`;
  };

  const sales = new Map(data.cases.map((sale) => [sale.id, sale]));
  const select = byId('sale');
  const minimumSurface = byId('surface-min');
  const maximumSurface = byId('surface-max');
  const clearFilter = byId('clear-filter');
  const slider = byId('surface-slider');
  const center = data.steps.indexOf(0);
  const testButton = byId('test-mode');
  const scenarioButton = byId('scenario-mode');
  let visibleSales = data.cases;

  function text(id, value) {
    byId(id).textContent = value;
  }

  function renderTest(sale) {
    const difference = sale.estimate - sale.actual;
    const error = Math.round(difference);
    const direction = error < 0 ? 'Sous-estimation' : error > 0 ? 'Surestimation' : 'Écart arrondi à zéro';
    text('estimate', money(sale.estimate));
    text('actual', money(sale.actual));
    text('estimate-direction', direction);
    text('signed-error', signed(difference, '$'));
    text('estimate-insight', error === 0
      ? 'Le prix prédit correspond au prix réel au dollar près.'
      : `Le modèle estime cette maison ${money(Math.abs(difference))} ${error < 0 ? 'en dessous' : 'au-dessus'} du prix de vente.`);

    const maximum = Math.max(sale.actual, sale.estimate, 1);
    byId('estimate-bar').style.width = `${Math.max(0, 100 * sale.estimate / maximum)}%`;
    byId('actual-bar').style.width = `${100 * sale.actual / maximum}%`;
    byId('test-band').classList.toggle('under', error < 0);
  }

  function renderScenario(sale) {
    const step = Number(slider.value);
    const change = data.steps[step];
    const [area, estimation] = sale.variants[step];
    const label = `${format(area)} pi² · ${signed(change, '%')}`;
    slider.setAttribute('aria-valuetext', label);
    text('surface-label', label);
    text('original-estimate', money(sale.estimate));
    text('scenario-estimate', money(estimation));
    text('scenario-difference', signed(estimation - sale.estimate, '$'));
    byId('scenario-band').classList.toggle('under', Math.round(estimation - sale.estimate) < 0);
  }

  function renderSale() {
    const sale = sales.get(select.value);
    text('case-id', `Vente ${sale.id}`);
    text('scenario-case-id', `Vente ${sale.id}`);
    text('case-area', `${format(sale.area)} pi²`);
    text('case-year', sale.year);
    text('case-quality', `${sale.quality} / 10`);
    text('case-garage', sale.garage ?? 'Non renseigné');
    renderTest(sale);
    renderScenario(sale);
  }

  function selectSale(id) {
    select.value = id;
    slider.value = center;
    renderSale();
  }

  function showMode(scenario) {
    testButton.setAttribute('aria-pressed', String(!scenario));
    scenarioButton.setAttribute('aria-pressed', String(scenario));
    byId('test-panel').hidden = select.disabled || scenario;
    byId('scenario-panel').hidden = select.disabled || !scenario;
  }

  function updateSurfaceFilter() {
    const lower = minimumSurface.value === '' ? 0 : minimumSurface.valueAsNumber;
    const upper = maximumSurface.value === '' ? Infinity : maximumSurface.valueAsNumber;
    const reversed = lower > upper;
    const invalidMinimum = !minimumSurface.validity.valid || reversed;
    const invalidMaximum = !maximumSurface.validity.valid || reversed;
    const valid = !invalidMinimum && !invalidMaximum;
    minimumSurface.setAttribute('aria-invalid', String(invalidMinimum));
    maximumSurface.setAttribute('aria-invalid', String(invalidMaximum));
    clearFilter.disabled = valid && minimumSurface.value === '' && maximumSurface.value === '';

    const previousId = select.value;
    visibleSales = valid ? data.cases.filter((sale) => sale.area >= lower && sale.area <= upper) : [];
    select.replaceChildren(...visibleSales.map((sale) => new Option(`Vente ${sale.id} · ${sale.district}`, sale.id)));

    const count = visibleSales.length;
    let status = `${format(count)} vente${count > 1 ? 's' : ''} sur ${format(data.cases.length)}`;
    if (!valid) {
      status = reversed ? 'Le minimum dépasse le maximum.' : 'Saisissez une surface entière, supérieure ou égale à 0.';
    }
    text('filter-status', status);
    select.disabled = count === 0;
    byId('case-actions').hidden = select.disabled;
    byId('case-profile').hidden = select.disabled;
    byId('empty-results').hidden = !select.disabled;

    if (count > 0) {
      const selectedId = [previousId, data.ordinary].find((id) => visibleSales.some((sale) => sale.id === id))
        ?? visibleSales[0].id;
      if (selectedId === previousId) {
        select.value = selectedId;
      } else {
        selectSale(selectedId);
      }
    }
    showMode(scenarioButton.getAttribute('aria-pressed') === 'true');
  }

  minimumSurface.addEventListener('input', updateSurfaceFilter);
  maximumSurface.addEventListener('input', updateSurfaceFilter);
  clearFilter.addEventListener('click', () => {
    minimumSurface.value = '';
    maximumSurface.value = '';
    minimumSurface.focus();
    updateSurfaceFilter();
  });
  select.addEventListener('change', () => selectSale(select.value));
  slider.addEventListener('input', () => renderScenario(sales.get(select.value)));
  byId('case-standard').addEventListener('click', () => {
    if (visibleSales.length === data.cases.length) {
      selectSale(data.ordinary);
      return;
    }
    const byPrice = [...visibleSales].sort((first, second) => first.actual - second.actual);
    selectSale(byPrice[Math.floor((byPrice.length - 1) / 2)].id);
  });
  byId('case-outlier').addEventListener('click', () => {
    const error = (sale) => Math.abs(sale.estimate - sale.actual);
    const largest = visibleSales.reduce((best, sale) => error(sale) > error(best) ? sale : best);
    selectSale(largest.id);
  });
  byId('scenario-reset').addEventListener('click', () => {
    slider.value = center;
    renderScenario(sales.get(select.value));
  });
  testButton.addEventListener('click', () => showMode(false));
  scenarioButton.addEventListener('click', () => showMode(true));

  text('test-count', format(data.cases.length));
  text('hero-mae', money(data.mae['Gradient Boosting']));
  text('gb-mae', money(data.mae['Gradient Boosting']));
  text('rf-mae', money(data.mae['Random Forest']));
  text('median-mae', money(data.mae['Prix médian']));
  slider.max = data.steps.length - 1;
  updateSurfaceFilter();
  document.querySelector('.workspace').hidden = false;
})();
