function [V, I] = kit_read_data(fname)
% Read one KIT4/KIT5 measurement file. V and I are [electrodes x injections].
% Currents in mA, voltages in V (see units_info).
S = load(fname);
V = S.voltages_matrix;
I = S.currents_matrix;
end
