function D = kit_gen_dataset(T, k, csv_file, cache_file, nmax)
% KIT_GEN_DATASET  Noise-free simulated data for the phantoms listed in
% csv_file (columns: id, then target parameters; one row per target).
% Data are simulated on the finer model T.fm_sim. Noise is added later, in
% Python, with the noise level estimated from the real repeat measurements.
P = dlmread(csv_file, ',', 1, 0);
ids = unique(P(:, 1))';
if nargin >= 5 && ~isempty(nmax), ids = ids(1:min(nmax, end)); P = P(ismember(P(:, 1), ids), :); end
N = numel(ids);
if ~isempty(cache_file) && exist(cache_file, 'file')
    S = load(cache_file, 'D');
    if S.D.n == N && isequal(size(S.D.params), size(P)) && max(abs(S.D.params(:) - P(:))) < 1e-12
        D = S.D; fprintf('> Loaded %s\n', cache_file); return;
    end
end
img0 = mk_image(T.fm_sim, 1); v0 = fwd_solve(img0); v0 = v0.meas;
Y = zeros(numel(v0), N); t0 = tic;
for i = 1:N
    img = img0; img.elem_data = kit_phantom_sigma(T, k, P(P(:, 1) == ids(i), 2:end));
    v = fwd_solve(img); Y(:, i) = v.meas - v0;
    if mod(i, 50) == 0, fprintf('  %s: %d/%d phantoms (%.0f s)\n', T.name, i, N, toc(t0)); end
end
D = struct('Y', Y, 'n', N, 'ids', ids, 'params', P, 'v0', v0);
if ~isempty(cache_file), save(cache_file, 'D', '-v7'); end
end
