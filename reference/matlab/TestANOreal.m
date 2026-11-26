clear all; close all; clc;
%%
load AbileneData
% load AbiX3;
% load AbiX4;
n1 = 30; n2 = 20;
Y0   = Y; 
rank = 30;
Anos   = AnIndx(1:n1); 
Denum  = size(Anos, 2); 


for i = 1: rank
    [valu IndxPCA] = pca_ano(Y0, i);
    IndicesPCAs{i} = IndxPCA;
end
for j = 1: rank
    IND_p =  IndicesPCAs{1, j};
    ComEle = ismember(Anos, IND_p(1:n2));
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_PCA(j)= PoD;
    clear IND_p
end 

for i = 1: rank
    [valu IndxQRP] = qrp_ano(Y0, i);
    IndicesQRPs{i} = IndxQRP;
end
for j = 1: rank
    IND_qrp =  IndicesQRPs{1, j};
    ComEle = ismember(Anos, IND_qrp(1:n2));
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_QRP(j)= PoD;
    clear IND_qrp
end

% plot(1:rank ,PoDs_PCA, ':o'); ylim([0 1]); 
% xlabel('Number of basis'); ylabel('Detection rate'); grid on

flag_power = 1;
for i = 1: rank
    IndxAAt = FncAATano(Y0, i, flag_power);
    if nnz(IndxAAt)>200; clear valu IndxPCA
        for j = 1: 41; 
            IndxAAt = FncAATano(Y0, i, 1);
            if nnz(IndxAAt)<200 || j==41;
            break
            else clear IndxAAt
            end
        end
    end
    IndicesAAt{i} = IndxAAt;
end

for j = 1: rank
    IND_aa = IndicesAAt{1, j};
    ComEle = ismember(Anos, IND_aa(1:n2));
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_AAt(j)= PoD;
    clear IND_aa
end 

power = 1;
for i = 1: rank
    IndxAltPRJ = FncAltPRJano(Y0, i, power);
    if nnz(IndxAltPRJ)>200; clear valu IndxPCA
        for j = 1: 41; 
            IndxAltPRJ = FncAATano(Y0, i, 1);
            if nnz(IndxAltPRJ)<200 || j==41;
            break
            else clear IndxAltPRJ
            end
        end
    end
    IndicesAltPRJ{i} = IndxAltPRJ;
end
for j = 1: rank
    IND_apr = IndicesAltPRJ{1, j};
    ComEle = ismember(Anos, IND_apr(1:n2));
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_AltPRJ(j)= PoD;
    clear IND_apr
end 


plot(1:rank ,PoDs_PCA, ':o', 1:rank ,PoDs_AAt, ':*r', 1:rank, PoDs_AltPRJ, ':dk', 1:rank, PoDs_QRP,':sg'); 

ylim([0 1]); xlim([1 rank])
xlabel('Number of basis'); ylabel('Detection rate'); grid on
legend( 'PCA','RBAD', 'SSPBAD', 'QRP')
