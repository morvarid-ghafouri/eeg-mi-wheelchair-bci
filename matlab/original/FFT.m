clc
clear
close all

%******* *******%

filename= ['dataset\A09T.gdf'];
[Tsig,h] = sload(filename);
fs=250;
%% remove missing value
indx= find( isnan(Tsig));
Tsig(indx) = 0;

sig1=double(Tsig(:,1));
figure
plot(sig1,'b','linewidth',1)
title('train','fontsize',15)
%*******  *******%
filename= ['dataset\A09E.gdf'];
[Esig,h] = sload(filename);

indx= find( isnan(Esig));
Esig(indx) = 0;

sig2=double(Esig(:,1));
figure
plot(sig2,'r','linewidth',1)
title('test','fontsize',15)
%%
m= length(sig1);
f1= fft(sig1);
f1= abs(f1);
f1= f1(1:round(m/2));
r= linspace(0,fs/2,round(m/2));
figure
subplot(2,1,1)
stem(r,f1,'Marker','non','linewidth',1)
title('train','fontsize',15)
m= length(sig2);
f2= fft(sig2);
f2= abs(f2);
f2= f2(1:round(m/2));
r= linspace(0,fs/2,round(m/2));
subplot(2,1,2)
stem(r,f2,'r','Marker','non','linewidth',1)
title('test','fontsize',15)





