function indaa = FncAATano(Y, rank, flag_power)

A    = Y;
[m n]= size(Y); 

Omega = randn(n);
T = A*Omega;
  for icount = 1:flag_power
    T = A'*T;
    T = A*T;
  end
  
[Qaa,~] = qr(T,0);       % Approximate Principal Components
varqaa  = var(A'*Qaa);   % Variances captured
% for j = 1: m
% %     VarPro(j)= norm(Qaa(:, j)'*Y)^2/n; 
%     Pj = Qaa(:, j)'*Y;                   %%Projecting data onto orth. bases subspace
%     v_j = Pj*Pj'/n; VarPro(j) = v_j;     %%Taking the variance (of projected data)
% end
   
% Compute Yhat and Ytilde and their squared magnitudes
P      = Qaa(:, 1:rank);
C      = P*P';
Ctilde = eye(size(C)) - C;
Yhat   = C*Y;
Ytilde = Ctilde*Y;

% Compute SigmaAlphaSquared
phi1  = sum(varqaa(rank+1: end));
Lamb2 = varqaa.^2;  Lamb3 = varqaa.^3;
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
% IndxAAt = find(Ytilde_norm>=SigAlpha2);

indaa     = find(Ytilde_norm>=SigAlpha2);
Aa        = Ytilde_norm(indaa);
[~, indx] = sort(Aa,'descend');
indaa     = indaa(indx);


% AnomIndxPCA = find(Ytilde_norm>=SigAlpha2);
% Y2          = Ytilde_norm;
% Y2(Y2<SigAlpha2) = 0;
% [val, indx]      = sort(Y2,'descend');
% indxPCA          = indx(1: size(AnomIndxPCA,2));
% plot(1:m, Yhat_norm); xlim([0 m]); title('State Vector Squared Magnitude (PCA)'); figure
% plot(1:n, Ytilde_norm, 1:n, SigAlpha2, '--r'); xlim([0 n]); title('Residual Vector Squared Magnitude (PCA)'); 
end 
