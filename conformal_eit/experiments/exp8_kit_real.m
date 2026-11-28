function exp8_kit_real(root, quick)
% EXP8_KIT_REAL  Second real-data experiment: the KIT4/KIT5 phantoms of
% Hamilton et al. (Zenodo 10.5281/zenodo.24120439): an agar cylinder, an agar
% chest-shaped tank (KIT4, 16 electrodes, 2D-uniform) and a head-shaped tank
% with and without a resistive skull (KIT5, 32 electrodes, 3D).
%
% MATLAB part (this file): for each tank build the EIDORS models from the
% dataset's own meshes and injection patterns, the GREIT matrix and the pixel
% Jacobian, map the real voltages to model units, estimate the noise level
% (out-of-range residual; repeat differences are reported for reference), and simulate noise-free calibration data for the
% phantoms in data/kit_phantoms_<tank>.csv (written by make_kit_phantoms.py).
% Everything is saved to data/kit_<tank>.mat. Calibration and evaluation are
% done in Python (python_metrics/run_kit.py).
if nargin < 1 || isempty(root), root = fileparts(fileparts(mfilename('fullpath'))); end
if nargin < 2, quick = false; end
k = kit_cfg(quick);
for nm = {'cyl', 'chest', 'head'}
    name = nm{1};
    out = fullfile(root, 'data', ['kit_' name '.mat']);
    fprintf('\n=== KIT tank: %s ===\n', name);
    T = kit_tank(name, k, root);
    gopt = struct('img_size', [32 32], 'distr', 3, 'noise_figure', 0.5, 'target_size', 0.05);
    if strcmp(name, 'head'), gopt.target_plane = k.head.plane / T.scale; end
    ops = kit_ops_build(T.fm_rec, fullfile(root, 'data', ['conf_ops_kit_' name '.mat']), 0.2, gopt);

    % ---- real data in model units ----
    vh = fwd_solve(mk_image(T.fm_rec, 1)); vh = vh.meas;
    n = numel(T.files); Yr = zeros(ops.M, n); scl = zeros(1, n);
    for j = 1:n
        V = kit_read_data(fullfile(T.dir, T.files{j}));
        V0 = kit_read_data(fullfile(T.dir, T.refs{j}));
        scl(j) = (vh' * V0(:)) / (vh' * vh);          % one scalar per reference
        Yr(:, j) = (V(:) - V0(:)) / scl(j);
    end
    fit_res = norm(V0(:) - scl(end) * vh) / norm(V0(:));
    fprintf('> %d real measurements; voltage scale %.4g; homogeneous fit residual %.3f\n', n, mean(scl), fit_res);

    % ---- noise level ----
    % differences between repeated water-only measurements (reported only: they are
    % dominated by a slow change of the background conductivity, not by noise)
    f = dir(fullfile(T.dir, '*NoInc_1.mat')); f = {f.name}; d = [];
    for j = 1:numel(f)
        a = kit_read_data(fullfile(T.dir, f{j}));
        b = kit_read_data(fullfile(T.dir, strrep(f{j}, '_1.mat', '_2.mat')));
        d = [d; (a(:) - b(:)) / mean(scl) / sqrt(2)]; %#ok<AGROW>
    end
    % out-of-range residual (as for KTC2023), used when there are no repeats
    [U, Sv, ~] = svd(ops.Jp, 'econ'); sv = diag(Sv); r = sum(sv > sv(1) * 1e-8); U = U(:, 1:r);
    res = Yr - U * (U' * Yr);
    sig_oor = median(sqrt(sum(res.^2, 1) / max(ops.M - r, 1)));
    if isempty(d), sig_rep = NaN; else, sig_rep = sqrt(mean(d.^2)); end
    fprintf('> noise s.d.: repeats %.3g, out-of-range residual %.3g (model units)\n', sig_rep, sig_oor);

    % ---- simulated calibration data (noise-free) ----
    D = kit_gen_dataset(T, k, fullfile(root, 'data', ['kit_phantoms_' name '.csv']), ...
        fullfile(root, 'data', ['conf_kit_sim_' name '.mat']), k.N_sim);

    R = ops.R; Jp = ops.Jp; C = ops.C; dx = ops.dx; dxx = ops.dxx; dxy = ops.dxy; Dg = ops.Dg; plane = ops.plane; %#ok<NASGU>
    files = T.files; refs = T.refs; outline = T.outline; scale = T.scale; %#ok<NASGU>
    Ysim = D.Y; sim_ids = D.ids; %#ok<NASGU>
    save(out, 'R', 'Jp', 'C', 'dx', 'dxx', 'dxy', 'Dg', 'plane', 'files', 'refs', 'outline', 'scale', ...
        'Yr', 'scl', 'sig_rep', 'sig_oor', 'Ysim', 'sim_ids', 'fit_res', '-v7');
    fprintf('> saved %s\n', out);
end
end
