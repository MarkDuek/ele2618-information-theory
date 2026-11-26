clear all; close all; clc;
%%
L = 120; % (m) # links (:105)
F = 240; % # (n) OD-flows (:210)
T = 640; % (t) timesteps (:420)
RANK = 0.2*min(L, T); 
% sigL = 1/L; sigT = 1/T; sig2 = 0.1; Mf   = sigL.*randn(L, RANK); Mt   = sigT.*randn(RANK, T);X0   = Mf*Mt;  
sigF = 1/F; sigT = 1/T; 
sig2 = 0.1; % Additive Noise Variance
Mf   = sigF.*randn(F, RANK);
Mt   = sigT.*randn(RANK, T);
X0   = Mf*Mt;    
% Sparse Matrix
A0  = zeros(F, T); per = randperm(F*T); spr = 0.001; S0  = round(spr*F*T); A0(per(1:S0)) = round(rand(S0, 1))*2 - 1;
% Routing Matrix w/ Bernoulli Distribution random variables with probaility 0.05
R = binornd(1, 0.05, L, F); 
% Additive Noise 
E0 = sig2*randn(L, T);
[row indexes] = find(A0~=0); indexes = indexes';
UNIQ = unique(indexes);
% Superposition: Y0 = R*(X0 + A0) + E0;
LX0  = R*X0; 
SA0  = R*A0; 
[row2 indexes2] = find(SA0~=0); indexes2 = indexes2';
UNIQ2 = unique(indexes2);
Y0    = LX0 + SA0 + E0;
NONZ  = nnz(SA0);
% [Us Ss Vs] = svd(X0, 'econ');
clearvars -except RANK X0 A0 SA0 R E0 Y0 indexes UNIQ sig2
