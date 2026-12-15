clc
clear
close all

filename= ['dataset\A09T.gdf'];
[s,h] = sload(filename);
fs=250;
%% remove missing value
indx= find( isnan(s));
s(indx) = 0;

order=3;
fl=8;
fh=30;
wn= [fl fh] / (fs/2);
type= 'bandpass';
[b,a]= butter(order,wn,type);
s= filtfilt(b,a,s(:,1:22));
%%
group = h.EVENT.TYP;
pos= h.EVENT.POS;
duration = h.EVENT.DUR;
c1=0;
c2=0;
c3=0;
c4=0;
for i=1:length(group)
    ind= pos(i): pos(i) + duration(i)-1;
    trial = s(ind,:);
    if group(i) == 769
        c1= c1+1;
        data1(:,:,c1) = trial;
    elseif group(i) == 770
        c2= c2+1;
        data2(:,:,c2) = trial;
    elseif group(i) == 771
        c3= c3+1;
        data3(:,:,c3) = trial;
    elseif group(i) == 772
        c4= c4+1;
        data4(:,:,c4) = trial;
    end
end

% Welchplot(eeg,sti_f,filt,channel,name)
% function Welchplot_artifact(eeg,filt,channel,A,name)

%  [psd, f]=pwelch(eeg_data, nwin, noverlap, nfft, sample_freq)
             X=eeg(k,:,i,j)';

                w=500;
                noverlap=490;
%                 Fs=250;
                h = spectrum.welch('hann',w,100*noverlap/w);
                hpsd = psd(h,X,'NFFT',1024,'Fs',Fs);
                plot(hpsd.Frequencies,(hpsd.data));
%                 mtit(name{1})
                hold on
                
                 ymin=0;
                [Peak, PeakIdx] = findpeaks(hpsd.data);
                for l=1:size(PeakIdx,1)
                    if (hpsd.Frequencies(PeakIdx(l))>=sti_f(j)-0.5) && (hpsd.Frequencies(PeakIdx(l))<=sti_f(j)+0.5)
                        text(hpsd.Frequencies(PeakIdx(l)), Peak(l), sprintf('*', Peak(l)),'Color','red','FontSize',18);
                        plot([hpsd.Frequencies(PeakIdx(l));hpsd.Frequencies(PeakIdx(l))],[ymin*ones(1,numel(hpsd.data(PeakIdx(l))));hpsd.data(PeakIdx(l))],'r')
                    end
                    if (hpsd.Frequencies(PeakIdx(l))>=2*sti_f(j)-0.5) && (hpsd.Frequencies(PeakIdx(l))<=2*sti_f(j)+0.5)
                        text(hpsd.Frequencies(PeakIdx(l)), Peak(l), sprintf('*', Peak(l)),'Color','blue','FontSize',18);
                        plot([hpsd.Frequencies(PeakIdx(l));hpsd.Frequencies(PeakIdx(l))],[ymin*ones(1,numel(hpsd.data(PeakIdx(l))));hpsd.data(PeakIdx(l))],'b')
                    end
                end