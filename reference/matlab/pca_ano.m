function [valu, indpca] = pca_ano(Y, rank)
% % PCA-based for real-time data

[m n]   = size(Y); 
Y_meanV = mean(Y);
Y_meanM = repmat(Y_meanV, m, 1);
Y       = Y - Y_meanM;
COV_mat = 1/(n-1)*(Y*Y'); % sample covariance matrix
[U S V] = svd(COV_mat, 'econ');
Lambdas = diag(S); 
PCs     = V; % set of all Principal Components
% Compute Yhat and Yilde and their squared magnitudes
P      = V(:, 1: rank);
C      = P*P';
Ctilde = eye(size(C)) - C;
Yhat   = C*Y;
Yilde = Ctilde*Y;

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

for z = 1: size(Yilde, 2)
    normt = norm(Yilde(:, z))^2;
    Yilde_norm(z) = normt;
end 
indpca = find(Yilde_norm>=SigAlpha2);
Aa     = Yilde_norm(indpca);
[valu, indx] = sort(Aa,'descend');
indpca = indpca(indx);
% sort(MoAn,'descend');
% AnomIndxPCA = find(Yilde_norm>=SigAlpha2);
% Y2          = Yilde_norm;
% Y2(Y2<SigAlpha2) = 0;
% [val, indx]      = sort(Y2,'descend');
% indxPCA          = indx(1: size(AnomIndxPCA,2));
% plot(1:m, Yhat_norm); xlim([0 m]); title('State Vector Squared Magnitude (PCA)'); figure
% plot(1:m, Yilde_norm, 1:m, SigAlpha2, 'r-.'); xlim([0 m]); title('Residual Vector Squared Magnitude (PCA)'); 
end 
