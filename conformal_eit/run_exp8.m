% run_exp8.m  -  Experiment 8: the KIT4/KIT5 phantoms (Hamilton et al., Zenodo
% 10.5281/zenodo.24120439). Expects the three unzipped archives in
% conformal_eit/data/kit_download/ (AgarCylinderPhantom/, AgarChestPhantom/,
% HeadPhantom/) and the phantom lists data/kit_phantoms_<tank>.csv written by
%   python python_metrics/make_kit_phantoms.py --raw data/kit_download --out data
% Run:  run('conformal_eit/run_exp8.m')   (then python_metrics/run_kit.py)
clear; close all;
QUICK = false;
here = fileparts(mfilename('fullpath'));
proj = fileparts(here);
cd(proj);
run(fullfile(proj, 'init_env.m'));
addpath(fullfile(here, 'conformal'), fullfile(here, 'recon'), fullfile(here, 'sim'), ...
    fullfile(here, 'real'), fullfile(here, 'experiments'));
for t = {'cyl', 'chest', 'head'}
    if ~exist(fullfile(here, 'data', ['kit_phantoms_' t{1} '.csv']), 'file')
        error('Missing data/kit_phantoms_%s.csv: run python_metrics/make_kit_phantoms.py first.', t{1});
    end
end
exp8_kit_real(here, QUICK);
