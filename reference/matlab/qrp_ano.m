function [valu, indqrp] = qrp_ano(Y, rank)
% % QRP-based (& PCA-) for real-time data

[m n]   = size(Y); 
Y_meanV = mean(Y);
Y_meanM = repmat(Y_meanV, m, 1);
Y       = Y - Y_meanM;
COV_mat = 1/(n-1)*(Y*Y'); % sample covariance matrix
[U S V] = svd(COV_mat, 'econ');
[Q R P] = qr(COV_mat);
% [Q R P Indi] = QRP(COV_mat, rank);
Rv       = diag(R);
Lambdas  = diag(S); 
PCs      = V; % set of all Principal Components
% Compute Yhat and Ytilde and their squared magnitudes
P      = V(:, 1: rank);
Pq     = Q(:, 1: rank);
C      = P*P';
Cq     = Pq*Pq';
Ctilde = eye(size(C)) - C;
Ctq    = eye(size(Cq)) - Cq;
Yhat   = C*Y;
Ytilde = Ctilde*Y;
Ytq    = Ctq*Y;

% Compute SigmaAlphaSquared
phi1  = sum(Lambdas(rank+1: end));          phi1q  = sum(Rv(rank+1: end));
Lamb2 = Lambdas.^2;  Lamb3 = Lambdas.^3;    Lamb2q = Rv.^2;  Lamb3q = Rv.^3;
phi2  = sum(Lamb2(rank+1: end));            phi2q  = sum(Lamb2q(rank+1: end));
phi3  = sum(Lamb3(rank+1: end));            phi3q  = sum(Lamb3q(rank+1: end));
 
h0    = 1 - (2*phi1*phi3)/(3*phi2^2);       h0q    = 1 - (2*phi1q*phi3q)/(3*phi2q^2);
Ca    = 2.81; % 2.81 for 99.5% and 3.29 for 99.9%;
term1 = Ca*sqrt(2*phi2*h0^2)/phi1;              term1q = Ca*sqrt(2*phi2q*h0q^2)/phi1q;
term2 = phi2*h0*(h0 - 1)/phi1^2;                term2q  = phi2q*h0q*(h0q - 1)/phi1q^2;
SigAlpha2 = phi1*((term1 + 1 + term2)^(1/h0));  SigAl2q = phi1q*((term1q + 1 + term2q)^(1/h0q));

for z = 1: size(Ytq, 2)
    normh = norm(Ytq(:, z))^2;
    Ytq_norm(z) = normh;
end 

for z = 1: size(Ytilde, 2)
    normt = norm(Ytilde(:, z))^2;
    Ytilde_norm(z) = normt;
end 
% IndxPCA = find(Ytilde_norm>=SigAlpha2);
% IndxQR = find(Ytq_norm>=SigAl2q);

indqrp = find(Ytq_norm>=SigAlpha2);
Aa     = Ytq_norm(indqrp);
[valu, indx] = sort(Aa,'descend');
indqrp = indqrp(indx);

% MembP = ismember(UNIQ, IndxPCA); nnz(MembP)
% MembQ = ismember(UNIQ, IndxQR); nnz(MembQ)
end
% for i = 1: n
%     [IS  ~] = find(E(:, i)~=0);
%     [ISs ~] = find(Ss(:, i)~=0);
%     Memb    = ismember(ISs, IS);
%     Dif (i)  = size(IS, 1) - nnz(Memb);
% end

%%

% AnomIndxPCA = find(Ytilde_norm>=SigAlpha2);
% Y2          = Ytilde_norm;
% Y2(Y2<SigAlpha2) = 0;
% [val, indx]      = sort(Y2,'descend');
% indxPCA          = indx(1: size(AnomIndxPCA,2));
% plot(1:m, Yhat_norm); xlim([0 m]); title('State Vector Squared Magnitude (PCA)'); figure
% plot(1:m, Ytilde_norm, 1:m, SigAlpha2, 'r-.'); xlim([0 m]);
% title('Residual Vector Squared Magnitude (PCA)'); 