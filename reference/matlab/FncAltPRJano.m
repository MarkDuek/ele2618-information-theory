function [IndxAltPRJ indxG1 indxB2 indxPM3 indxM4] = FncAltPRJano(Y, rank, power)

[m n]  = size(Y);
for co = 1:4
% disp([ ' RPM # ' num2str(co)]);
     if co == 1; T2 = randn(m); % Random Matrix w/ Gaussian Distribution
      elseif co == 2; B = binornd(1, 0.5, m, m); T2 = B; % Random Matrix w/ Bernoulli Distribution
      elseif co == 3; T2 = round(rand(m))*2 - 1; % Random Matrix w/ +/-1 entries 
      else [T2, v] = randfixedsum(m, m, 1, 0.0001, 0.99); % Markov matrix
    end 
for i = 1: power % i = 1:power + 1 and power = 1 here!
        T1  = Y'*T2;
        T2  = Y*T1;
end

[Q2,R2] = qr(T2, 0);
varq2   = var(Y'*Q2); 
% COV_mat = cov(Y'); [U S V] = svd(COV_mat, 'econ'); S = diag(S); (just for comparing purpose)
P    = Q2(:, 1:rank);
C    = P*P';
Ctilde = eye(size(C)) - C;
Yhat   = C*Y;
Yilde = Ctilde*Y;

% Compute SigmaAlphaSquared
phi1  = sum(varq2(rank+1: end));
Lamb2 = varq2.^2;  Lamb3 = varq2.^3;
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
IndxAltPRJ = find(Yilde_norm>=SigAlpha2);
% Y2          = Yilde_norm;
% Y2(Y2<SigAlpha2) = 0;
% [val, indx]      = sort(Y2,'descend');
% IndxAltPRJ          = indx(1: size(AnomIndxAltPRJ,2));

    if co == 1;       indxG1 = IndxAltPRJ;
      elseif co == 2; indxB2 = IndxAltPRJ; 
      elseif co == 3; indxPM3 = IndxAltPRJ; 
    else              indxM4 = IndxAltPRJ;
    end
end 
[MAX, IND] = max([length(indxG1), length(indxB2),length(indxPM3),length(indxM4)]);
 if IND == 1;       IndxAltPRJ = indxG1;
      elseif IND == 2; IndxAltPRJ = indxB2; 
      elseif IND == 3; IndxAltPRJ = indxPM3; 
  else              IndxAltPRJ = indxM4;
 end
% plot(1:n, Yhat_norm);  xlim([0 n]); title('State Vector Squared Magnitude (BRP)'); figure
% plot(1:n, Yilde_norm, 1:n, SigAlpha2, '--r'); xlim([0 n]); title('Residual Vector Squared Magnitude (BRP)'); 

