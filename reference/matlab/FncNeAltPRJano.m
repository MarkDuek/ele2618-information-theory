function [IndxNeAltPRJ] = FncNeAltPRJano(Y, rank, poewr_in, power)

A = Y;
[m n] = size(Y); 
P2 = randn(m); 
for i = 1: power % i = 1:power + 1 and power = 1 here!
        P1  = A'*P2;
        for icount = 1:poewr_in
               P1 = A*P1;
               P1 = A'*P1;
        end
        P2  = A*P1;
        for icount = 1: poewr_in
              P2 = A'*P2;
              P2 = A*P2;
        end
end

[Qne, ~] = qr(P2, 0);
varQne   = var(A'*Qne); 
   
% Compute Yhat and Ytilde and their squared magnitudes
P      = Qne(:, 1:rank);
C      = P*P';
Ctilde = eye(size(C)) - C;
Yhat   = C*Y;
Ytilde = Ctilde*Y;

% Compute SigmaAlphaSquared
phi1  = sum(varQne(rank+1: end));
Lamb2 = varQne.^2;  Lamb3 = varQne.^3;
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

for z = 1: size(Ytilde, 2)
    normt = norm(Ytilde(:, z))^2;
    Ytilde_norm(z) = normt;
end 
IndxNeAltPRJ = find(Ytilde_norm>=SigAlpha2);
% plot(1:m, Ytilde_norm, 1:m, SigAlpha2, 'r-.'); xlim([0 m]); title('Residual Vector Squared Magnitude (PCA)'); 
end
