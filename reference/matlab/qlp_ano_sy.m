function indqlp = qlp_ano_sy(Y, rank)

[m n]   = size(Y); 
COV_mat = 1/(n-1)*(Y*Y');               % sample covariance matrix
% [Q R P] = qr(COV_mat);
[Qa Ra Pa] = qr(COV_mat); [Q R P] = qr(Ra');
% [Q R P Indi] = QRP(COV_mat, rank);
Rv       = diag(R);
PCs      = Q;                           % set of all Principal Components
% Compute Yhat and Ytilde and their squared magnitudes
Pq     = Q(:, 1: rank);
Cq     = Pq*Pq';
Ctq    = eye(size(Cq)) - Cq;
Ytq    = Ctq*Y;

% Compute SigmaAlphaSquared
phi1q  = sum(Rv(rank+1: end));
Lamb2q = Rv.^2;  Lamb3q = Rv.^3;
phi2q  = sum(Lamb2q(rank+1: end));
phi3q  = sum(Lamb3q(rank+1: end));
 
h0q     = 1 - (2*phi1q*phi3q)/(3*phi2q^2);
Ca      = 2.81; % 2.81 for 99.5% and 3.29 for 99.9%;
term1q  = Ca*sqrt(2*phi2q*h0q^2)/phi1q;
term2q  = phi2q*h0q*(h0q - 1)/phi1q^2;
SigAl2q = phi1q*((term1q + 1 + term2q)^(1/h0q));

for z = 1: size(Ytq, 2)
    normh = norm(Ytq(:, z))^2;
    Ytq_norm(z) = normh;
end

indqlp       = find(Ytq_norm>=SigAl2q);
Aa           = Ytq_norm(indqlp);
[~, indx]    = sort(Aa,'descend');
indqlp       = indqlp(indx);

% MembP = ismember(UNIQ, IndxPCA); nnz(MembP)
% MembQ = ismember(UNIQ, IndxQR); nnz(MembQ)
end
% for i = 1: n
%     [IS  ~] = find(E(:, i)~=0);
%     [ISs ~] = find(Ss(:, i)~=0);
%     Memb    = ismember(ISs, IS);
%     Dif (i)  = size(IS, 1) - nnz(Memb);
% end