function ops = kit_ops_build(fmdl, cache_file, greit_radius, greit_opt)
% KIT_OPS_BUILD  Reconstruction operators for a (normalised) KIT tank model.
% Same as ops_build_generic, but the pixel pitch and the in-tank pixels are
% taken from the GREIT reconstruction grid, so non-circular tanks work.
%   ops.R   P x M   GREIT reconstruction matrix (EIDORS mk_GREIT_model)
%   ops.Jp  M x P   pixel Jacobian (exact element-to-pixel volume fractions)
%   ops.C   P x 2   pixel centres, ops.dx pitch, ops.Dg neighbour differences
if nargin < 3 || isempty(greit_radius), greit_radius = 0.2; end
if nargin < 4 || isempty(greit_opt)
    greit_opt = struct('img_size', [32 32], 'distr', 3, 'noise_figure', 0.5, 'target_size', 0.05);
end
if ~isempty(cache_file) && exist(cache_file, 'file')
    S = load(cache_file, 'ops'); ops = S.ops;
    fprintf('> Loaded operators from %s\n', cache_file); return;
end
fprintf('> Building operators (slow, cached afterwards)...\n');
img = mk_image(fmdl, 1.0);
imdl = mk_GREIT_model(img, greit_radius, 5, greit_opt);
R = imdl.solve_use_matrix.RM;
[P, M] = size(R);
rec = imdl.rec_model; Nt = size(rec.elems, 1);
tc = zeros(Nt, 2);
for k = 1:Nt, tc(k, :) = mean(rec.nodes(rec.elems(k, :), 1:2), 1); end
if Nt == 2 * P, C = (tc(1:2:end, :) + tc(2:2:end, :)) / 2; else, C = tc(1:P, :); end
% pixel pitch along x and y (the GREIT grid covers the tank's bounding box, so
% pixels are rectangular when the tank is not round)
ux = unique(round(C(:, 1) * 1e9) / 1e9); uy = unique(round(C(:, 2) * 1e9) / 1e9);
dxx = min(diff(ux)); dxy = min(diff(uy)); dx = sqrt(dxx * dxy);
plane = 0;
if size(fmdl.nodes, 2) == 3
    if isfield(greit_opt, 'target_plane'), plane = greit_opt.target_plane;
    else
        el = zeros(numel(fmdl.electrode), 3);
        for e = 1:numel(fmdl.electrode), el(e, :) = mean(fmdl.nodes(fmdl.electrode(e).nodes, :), 1); end
        plane = mean(el(:, 3));
    end
end
% each pixel is a vertical column through the whole tank (the agar targets are
% vertically uniform; the head target is a vertical cylinder)
xyzr = [C(:, 1)'; C(:, 2)'; (dx / sqrt(pi)) * ones(1, P)];   % circle of the pixel's area
[C_vol, failed] = mk_c2f_circ_mapping(fmdl, xyzr);
if any(failed), warning('mk_c2f_circ_mapping: %d pixels failed', sum(failed)); end
Jp = full(calc_jacobian(img) * C_vol);
DX = abs(C(:, 1) - C(:, 1)'); DY = abs(C(:, 2) - C(:, 2)');
nb = (abs(DX - dxx) < 0.05 * dxx & DY < 0.05 * dxy) | (DX < 0.05 * dxx & abs(DY - dxy) < 0.05 * dxy);
[ii, jj] = find(triu(nb));
E = numel(ii);
Dg = sparse([1:E, 1:E]', [ii; jj], [ones(E, 1); -ones(E, 1)], E, P);
ops = struct('R', R, 'Jp', Jp, 'C', C, 'dx', dx, 'dxx', dxx, 'dxy', dxy, 'Dg', Dg, 'P', P, 'M', M, ...
    'sig_px', sqrt(sum(R.^2, 2)), 'plane', plane);
if ~isempty(cache_file)
    dd = fileparts(cache_file); if ~isempty(dd) && ~exist(dd, 'dir'), mkdir(dd); end
    save(cache_file, 'ops', '-v7');
end
fprintf('> Operators ready: P = %d pixels, M = %d measurements\n', P, M);
end
