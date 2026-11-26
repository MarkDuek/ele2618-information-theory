clear all; close all; clc;
%%
load DaPa01
RANK = 10;
for i = 1: RANK
    [IndxPCA] = FncPCAano(Y0, i);
    IndicesPCAs{i} = IndxPCA;
end

flag_power = 1;
for i = 1: RANK
    [IndxAAt] = FncAATano(Y0, i, flag_power);
    IndicesAAt{i} = IndxAAt;
end

power = 1;
for i = 1: RANK
    [IndxAltPRJ] = FncAltPRJano(Y0, i, power);
    IndicesAltPRJ{i} = IndxAltPRJ;
end

for i = 1: RANK
    IndxQRP = qrp_ano_sy(Y0, i);
    IndicesQRPs{i} = IndxQRP;
end

for i = 1: RANK
    IndxQLP = qlp_ano_sy(Y0, i);
    IndicesQLPs{i} = IndxQLP;
end


% for i = 1: RANK
%     IndxDIR = fnc_dir_qrp(Y0, i);
%     IndicesDIR{i} = IndxDIR;
% end


%%
    Denum  = size(UNIQ, 2);

for j = 1: RANK
    ComEle = ismember(UNIQ, IndicesPCAs{1, j});
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_PCA(j)= PoD;
end 

for j = 1: RANK
    ComEle = ismember(UNIQ, IndicesAAt{1, j});
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_AAt(j)= PoD;
end 
%  
for j = 1: RANK
    ComEle = ismember(UNIQ, IndicesAltPRJ{1, j});
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_AltPRJ(j)= PoD;
end


for j = 1: RANK
    ComEle = ismember(UNIQ, IndicesQRPs{1, j});
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_QRP(j)= PoD;
end 

for j = 1: RANK
    ComEle = ismember(UNIQ, IndicesQLPs{1, j});
    Numr   = sum(ComEle);
    PoD    = Numr/Denum;
    PoDs_QLP(j)= PoD;
end 
% for j = 1: RANK
%     ComEle = ismember(UNIQ, IndicesDIR{1, j});
%     Numr   = sum(ComEle);
%     PoD    = Numr/Denum;
%     PoDs_DIR(j)= PoD;
% end 

% subplot(2,1,1);
plot(1: RANK,PoDs_PCA,':rx', 1:RANK,PoDs_AAt,':*m', 1:RANK,PoDs_AltPRJ,':ok', ...
    1:RANK, PoDs_QRP,':d',  1:RANK, PoDs_QLP,':s'); 
xlim([1 RANK]); ylim([0 1]);  grid on
xlabel('Number of basis'); ylabel('Detection rate'); 
% title('Data model: Y_0 = R(X_0 + A_0) + E_0; (\sigma^2(E_0) = 0.1)')
title('Y_0 = R(X_0 + A_0) + E_0')
legend( 'PCA','RBAD', 'SSPBAD', 'QRP', 'QLP')

% subplot(2,1,2);
% plot(1: RANK,PoDs_PCA, ':x', 1:RANK,PoDs_AAt, ':*r', 1:RANK,PoDs_AltPRJ, ':+k','LineWidth',1.5); xlim([1 24]);
% ylim([0 1]);  grid on
% xlabel('Number of basis'); ylabel('Detection rate'); 
% % title('Data model: Y_0 = R(X_0 + A_0) + E_0; (\sigma^2(E_0) = 0.05)')
% legend( 'PCA','AAt', 'AltPRJ')




% for j = 1: RANK
%     ComEle = ismember(UNIQ, IndicesNeAltPRJ{1, j});
%     Numr   = sum(ComEle);
%     Denum  = size(UNIQ, 2);
%     PoD    = Numr/Denum;
%     PoDs_NeAltPRJ(j)= PoD;
% end 



% plot(1: 10, PoDs_PCA, ':o', 1:10, PoDs_BRP, ':>r',1:10,PoDs_SENS, ':pk'); ylim([0 1]);hold on
% plot(1: 10, PoDs_PCA01, '-.s', 1:10, PoDs_BRP01, '-.sr', 1:10,PoDs_SENS01, '-.dk'); ylim([0 1]);
% title('Data model: Y_0 = R(X_0 + A_0) + E_0')
% xlabel('Rank(X_0)')
% ylabel('Probability of Detection (P_D)')
% legend( 'PCA:\sigma^2=0.05','BRP:\sigma^2=0.05', 'SENS:\sigma^2=0.05', 'PCA:\sigma^2=0.1','BRP:\sigma^2=0.1', 'SENS:\sigma^2=0.1');
