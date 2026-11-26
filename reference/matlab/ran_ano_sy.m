% function indran = ran_ano_sy(Y, rank)
clear all; clc
load DaPa01
Y = Y0; rank = RANK;
[m n]   = size(Y); 
% Phi_Ach = (sqrt(n/3)^-0.5)*randsrc(m, n,[-1 0 1; 1/6 4/6 1/6]);
% MUL_mat = Phi_Ach*Y'; [U S V] = svd(MUL_mat, 'econ');
COV_mat2 = 1/(n-1)*(Y*Y'); %[U2 S V] = svd(COV_mat2, 'econ');
[V R P]  = qr(COV_mat2); S = diag(diag(R));
% Ss = [diag(S) diag(S2)];
Lambdas = diag(S); 
PCs     = V; % set of all Principal Components
% Compute Yhat and Yt and their squared magnitudes
P      = V(:, 1: rank);
C      = P*P';
Ctilde = eye(size(C)) - C;
Yhat   = C*Y;
Yt     = Ctilde*Y;

% Compute SigmaAlphaSquared
phi1  = sum(Lambdas(rank+1: end));
Lamb2 = Lambdas.^2;  Lamb3 = Lambdas.^3;
phi2  = sum(Lamb2(rank+1: end));
phi3  = sum(Lamb3(rank+1: end));

h0    = 1 - (2*phi1*phi3)/(3*phi2^2);
Ca    = 2.81; % 2.81 for 99.5% and 3.29 for 99.9%;
term1 = Ca*sqrt(2*phi2*h0^2)/phi1;
term2 = phi2*h0*(h0 - 1)/phi1^2;
SigAlpha2 = phi1*((term1 + 1 + term2)^(1/h0));

for z = 1: size(Yhat, 2)
    normh = norm(Yhat(:, z))^2;
    Yhat_norm(z) = normh;
end 

for z = 1: size(Yt, 2)
    normt = norm(Yt(:, z))^2;
    Yt_norm(z) = normt;
end 

indran       = find(Yt_norm>=SigAlpha2);
Aa           = Yt_norm(indran);
[~, indx]    = sort(Aa,'descend');
indran       = indran(indx);

MembP = ismember(UNIQ, indran); nnz(MembP)
% MembQ = ismember(UNIQ, IndxQR); nnz(MembQ)
To        = trace(COV_mat2*inv(S))/m;
indran_To = find(Yt_norm>=To);
MembT     = ismember(UNIQ, indran_To); nnz(MembT)

plot(1:n, Yt_norm, 1:n, SigAlpha2, 'r',  1:n, To, 'k'); xlim([0 m]); 
title('Residual Vector Squared Magnitude (PCA)');

% end
% for i = 1: n
%     [IS  ~] = find(E(:, i)~=0);
%     [ISs ~] = find(Ss(:, i)~=0);
%     Memb    = ismember(ISs, IS);
%     Dif (i) = size(IS, 1) - nnz(Memb);
% end