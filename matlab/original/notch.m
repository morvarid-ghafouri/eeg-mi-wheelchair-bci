clc
clear
close all

%******* normal EEG *******%
filename= ['dataset\A09T.gdf'];
[Tsig,h] = sload(filename);
fs=250;
%% remove missing value
indx= find( isnan(Tsig));
Tsig(indx) = 0;

sig1=double(Tsig(:,1));
figure
plot(sig1,'b','linewidth',1)
title('EEG','fontsize',15)
%%
%% design filter
fl=49;
fh= 51;
order =3;
wn= [fl fh]/(fs/2);
type = 'stop';
[b,a] = butter(order,wn,type);
%% apply filtre
sigf= filtfilt(b,a,sig1);

figure
subplot(2,1,1)
plot(sig1,'r','linewidth',0.5)
title('original EEG','fontsize',15)
subplot(2,1,2)
plot(sigf,'b','linewidth',0.5)
title('filtered EEG','fontsize',15)


m= length(sig1);
f1= fft(sig1);
f1= abs(f1);
f1= f1(1:round(m/2));
r= linspace(0,fs/2,round(m/2));
figure
subplot(2,1,1)
stem(r,f1,'Marker','non','linewidth',1)
title('original EEG coef','fontsize',15)

f2= fft(sigf);
f2= abs(f2);
f2= f2(1:round(m/2));
subplot(2,1,2)
stem(r,f2,'Marker','non','linewidth',1)
title('filtered EEG coef','fontsize',15)



