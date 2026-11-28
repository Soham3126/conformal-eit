function sig_el = kit_phantom_sigma(T, k, tg)
% KIT_PHANTOM_SIGMA  Element conductivities (background 1) of the simulation
% mesh for one phantom. tg rows: [cx cy a b theta rel] (agar ellipses) or
% [cx cy r rel] (head: vertical cylinder of height k.head.incl_height around
% the image plane). Parameters come from kit_phantoms_<tank>.csv, written by
% python_metrics/make_kit_phantoms.py so that MATLAB and Python use the same phantoms.
fm = T.fm_sim;
ctr = zeros(size(fm.elems, 1), size(fm.nodes, 2));
for d = 1:size(fm.nodes, 2), ctr(:, d) = mean(reshape(fm.nodes(fm.elems, d), size(fm.elems)), 2); end
sig_el = ones(size(fm.elems, 1), 1);
for j = 1:size(tg, 1)
    t = tg(j, :);
    if strcmp(T.name, 'head')
        z0 = k.head.plane / T.scale; hh = k.head.incl_height / T.scale / 2;
        ie = sum((ctr(:, 1:2) - t(1:2)).^2, 2) <= t(3)^2 & abs(ctr(:, 3) - z0) <= hh;
        sig_el(ie) = 1 + t(4);
    else
        d = ctr(:, 1:2) - t(1:2); th = t(5);
        u = d(:, 1) * cos(th) + d(:, 2) * sin(th); v = -d(:, 1) * sin(th) + d(:, 2) * cos(th);
        sig_el((u / t(3)).^2 + (v / t(4)).^2 <= 1) = 1 + t(6);
    end
end
end
