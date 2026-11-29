"""Run paired held-out band ablations and export the complete audit trail."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


BANDS = {
    'vis4': (460, 550, 620, 675),
    'vis6': (460, 500, 550, 585, 620, 675),
    'nir6': (460, 550, 620, 675, 745, 770),
}
CAPS = (0, 5, 10, 20, 30)
CATEGORIES = ('green', 'red', 'sunscald', 'scab')
HALF_WIDTH = 8
DUPLICATE_RMS = 0.0015
BLOCK_SIZE = 4
FOLDS = 5
FOLD_SEED = 1916
BOOTSTRAP_SEED = 931
BOOTSTRAPS = 4000
L2 = 0.08


def groups_for(records, spectra):
    """Keep exact duplicates together before removing them from evaluation."""
    parent = list(range(len(records)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(left, right):
        first, second = sorted((root(left), root(right)))
        parent[second] = first

    blocks = {}
    fingerprints = defaultdict(list)
    for i, record in enumerate(records):
        block = record['sheet'], (record['number'] - 1) // BLOCK_SIZE
        join(i, blocks.setdefault(block, i))
        fingerprints[record['fingerprint']].append(i)

    for i, spectrum in enumerate(spectra):
        squared_rms = np.mean((spectra[:i] - spectrum) ** 2, axis=1)
        for j in np.flatnonzero(squared_rms <= DUPLICATE_RMS ** 2):
            join(i, int(j))

    keep = []
    conflict = 0
    for indices in fingerprints.values():
        for index in indices[1:]:
            join(indices[0], index)
        if len({records[i]['category'] for i in indices}) == 1:
            keep.append(indices[0])
        else:
            conflict += len(indices)
    keep.sort()
    return keep, [f'G{root(i) + 1:03d}' for i in keep], conflict


def grouped_folds(groups, categories):
    members = defaultdict(list)
    for i, group in enumerate(groups):
        members[group].append(i)
    category_idx = np.array([CATEGORIES.index(category) for category in categories])
    target = np.bincount(category_idx, minlength=len(CATEGORIES)) / FOLDS
    if np.any(target == 0):
        raise ValueError('All four categories must be represented')
    rng = np.random.default_rng(FOLD_SEED)
    priority = [members[group] for group in rng.permutation(list(members))]
    priority.sort(key=len, reverse=True)
    counts = np.zeros((FOLDS, len(CATEGORIES)), dtype=int)
    assignment = np.full(len(groups), -1, dtype=int)
    for indices in priority:
        added = np.bincount(category_idx[indices], minlength=len(CATEGORIES))
        # Minimize the incremental category imbalance with a smaller overall size penalty.
        cost = np.sum(((counts + added - target) ** 2 - (counts - target) ** 2) / target, axis=1)
        total_target = len(groups) / FOLDS
        load = counts.sum(axis=1)
        cost += 0.25 * ((load + len(indices) - total_target) ** 2 - (load - total_target) ** 2) / total_target
        fold = int(np.argmin(cost))
        counts[fold] += added
        assignment[indices] = fold
    if np.any(counts[:, :2].sum(axis=1) == 0) or np.any(counts[:, 2:].sum(axis=1) == 0):
        raise ValueError('Validation and test folds require both binary classes')
    return assignment


def design(features, y, train):
    mean = features[train].mean(axis=0)
    std = features[train].std(axis=0)
    std[std < 1e-12] = 1
    matrix = np.column_stack((np.ones(len(y)), (features - mean) / std))
    x, labels = matrix[train], y[train]
    weight = np.where(labels, 0.5 / labels.sum(), 0.5 / (~labels).sum())
    penalty = np.diag([0] + [L2] * features.shape[1])
    coef = np.zeros(x.shape[1])

    def loss(params):
        logits = x @ params
        return weight @ (np.logaddexp(0, logits) - labels * logits) + 0.5 * params @ penalty @ params

    for _ in range(60):
        probability = 1 / (1 + np.exp(-np.clip(x @ coef, -40, 40)))
        gradient = x.T @ (weight * (probability - labels)) + penalty @ coef
        if np.linalg.norm(gradient, ord=np.inf) < 1e-9:
            return (matrix @ coef).round(9)
        curvature = weight * probability * (1 - probability)
        hessian = (x.T * curvature) @ x + penalty
        step = np.linalg.solve(hessian, gradient)
        old = loss(coef)
        stride = 1.0
        while loss(coef - stride * step) > old and stride > 2 ** -20:
            stride *= 0.5
        coef -= stride * step
    raise RuntimeError('Logistic regression did not converge')


def threshold(scores, cap):
    allowed = len(scores) * cap // 100
    return float(np.sort(scores)[::-1][allowed])


def measure(prediction, y, categories):
    result = {'by_category': {}}
    for category in CATEGORIES:
        selected = categories == category
        result['by_category'][category] = {
            'n': int(selected.sum()),
            'errors': int((prediction[selected] != y[selected]).sum()),
        }
    result.update(fn=int((y & ~prediction).sum()), fp=int((~y & prediction).sum()),
                  tp=int((y & prediction).sum()), tn=int((~y & ~prediction).sum()))
    return result


def paired(candidate, reference, positives, groups):
    rescued = positives & candidate & ~reference
    harmed = positives & ~candidate & reference
    # Resample only positive-containing blocks. Units are index-based, not fruit identities.
    _, group_number = np.unique(np.asarray(groups)[positives], return_inverse=True)
    totals = np.bincount(group_number)
    net = np.bincount(group_number, weights=(harmed.astype(int) - rescued.astype(int))[positives])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(0, len(totals), size=(BOOTSTRAPS, len(totals)))
    estimates = net[sample].sum(axis=1) / totals[sample].sum(axis=1)
    return {
        'rescued': int(rescued.sum()),
        'harmed': int(harmed.sum()),
        'delta_fnr': round(float(net.sum() / totals.sum()), 7),
        'interval': np.quantile(estimates, (0.025, 0.975)).round(7).tolist(),
        'positive_groups': len(totals),
    }


def evaluate_instrument(records, grid):
    spectra = np.asarray([record['reflectance'] for record in records])
    keep, groups, conflict = groups_for(records, spectra)
    retained = [records[i] for i in keep]
    spectra = spectra[keep]
    categories = np.asarray([record['category'] for record in retained])
    y = np.asarray([record['damaged'] for record in retained], dtype=bool)
    folds = grouped_folds(groups, categories)
    results = {str(cap): {'models': {}} for cap in CAPS}
    models = {}
    for model, centers in BANDS.items():
        features = np.column_stack([spectra[:, np.abs(grid - center) <= HALF_WIDTH].mean(axis=1)
                                    for center in centers])
        scores = np.empty(len(y))
        decisions = {str(cap): np.empty(len(y), dtype=bool) for cap in CAPS}
        audit = []
        for fold in range(FOLDS):
            test = folds == fold
            calibration = folds == (fold + 1) % FOLDS
            trained = design(features, y, ~(test | calibration))
            scores[test] = trained[test]
            negatives = trained[calibration & ~y]
            cutoffs = {}
            for cap in CAPS:
                cut = threshold(negatives, cap)
                decisions[str(cap)][test] = trained[test] > cut
                cutoffs[str(cap)] = {'threshold': cut, 'false_positives': int((negatives > cut).sum())}
            audit.append({'fold': fold + 1, 'calibration_healthy': len(negatives), 'cutoffs': cutoffs})
        for cap, prediction in decisions.items():
            results[cap]['models'][model] = measure(prediction, y, categories)
        models[model] = {'scores': scores, 'decisions': decisions, 'audit': audit}
    for cap in results:
        candidate = models['nir6']['decisions'][cap]
        results[cap]['paired'] = {
            reference: paired(candidate, models[reference]['decisions'][cap], y, groups)
            for reference in ('vis4', 'vis6')
        }
    chart_grid = (grid - grid[0]) % 4 == 0
    output_records = [
        {
            'id': record['id'], 'category': record['category'], 'damaged': record['damaged'],
            'group': groups[i], 'fold': int(folds[i]) + 1,
            'reflectance': spectra[i, chart_grid].round(6).tolist(),
            'scores': {model: float(r['scores'][i]) for model, r in models.items()},
            'decisions': {model: {cap: bool(values[i]) for cap, values in r['decisions'].items()}
                          for model, r in models.items()},
        }
        for i, record in enumerate(retained)
    ]
    return {
        'raw_count': len(records), 'retained': len(retained), 'groups': len(set(groups)),
        'exact_duplicates_removed': len(records) - len(retained) - conflict,
        'conflicting_records_removed': conflict,
        'positive': int(y.sum()), 'negative': int((~y).sum()),
        'grid': grid[chart_grid].tolist(), 'operating_points': results,
        'records': output_records, 'checks': {model: r['audit'] for model, r in models.items()},
    }


def evaluate(data):
    grid = np.asarray(data['grid_nm'])
    return {
        'source': data['source'], 'archive_sha256': data['archive_sha256'],
        'workbook_sha256': data['workbook_sha256'],
        'schema': 1, 'caps': CAPS, 'bands': BANDS, 'half_width_nm': HALF_WIDTH,
        'instruments': {
            device: evaluate_instrument([record for record in data['records'] if record['instrument'] == device], grid)
            for device in ('hyper', 'point')
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/spectra.json'))
    parser.add_argument('--output', type=Path, default=Path('docs'))
    args = parser.parse_args()
    report = evaluate(json.loads(args.input.read_bytes()))
    encoded = json.dumps(report, ensure_ascii=False, separators=(',', ':')).encode()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'audit.json').write_bytes(encoded + b'\n')
    (args.output / 'data.js').write_bytes(b'window.APPLE_AUDIT = ' + encoded + b';\n')
    for device, data in report['instruments'].items():
        operating = data['operating_points']['10']
        print(device, 'retained', data['retained'], 'groups', data['groups'],
              'positive', data['positive'], 'negative', data['negative'])
        print({key: {field: val for field, val in model.items() if field != 'by_category'}
               for key, model in operating['models'].items()})
        print(operating['paired'])


if __name__ == '__main__':
    main()
