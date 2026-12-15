clc
clear
close all
tic

subject= ['1','2','3','4','5','6','7','8','9'];

% for sbj=1:size(subject,2)
C=0;
filename= ['dataset\A09T.gdf'];
[cnt,h] = sload(filename);
%% remove missing value
indx= find( isnan(cnt));
cnt(indx) = 0;
% % % % % % % % % %
Fs=250;
bands=[4:4:36;8:4:40];
%     bands=[8;30];
k=6;
for iter=1:k
    featuretest1= [];
    featuretest2 = [];
    featuretest3= [];
    featuretest4 = [];
    featuretrain1= [];
    featuretrain2= [];
    featuretrain3= [];
    featuretrain4= [];
    for bn= 1:size(bands,2)
        wn= bands(:,bn);
        %% step 2:  band pass filtering to get beta and mu band information
        [b,a]=butter(3,[wn']/(Fs/2),'bandpass');
        cnt_band=filtfilt(b,a,cnt);
        %             %% step 3: source localization using spacial filters
        %             x= nfo.xpos;
        %             y= nfo.ypos;
        %             points=[x';y'];
        %             type= 'car';
        %             [cnt_band] = myspecialFilter(cnt_band,type,points);
        %% step 4: seperate trials
        % ******* crop trials from eeg ****
        group= h.EVENT.TYP;;
        pos= h.EVENT.POS;
        
        duration= h.EVENT.DUR;
        c1=0;
        c2=0;
        c3=0;
        c4=0;
        for i=1:length(group)
            ind= pos(i):pos(i)+duration(i)-1;
            trial= cnt_band(ind,:);
            if group(i)== 769
                c1=c1+1;
                data1(:,:,c1) = trial;
            elseif group(i)== 770
                c2=c2+1;
                data2(:,:,c2) = trial;
            elseif group(i)== 771
                c3=c3+1;
                data3(:,:,c3) = trial;
            elseif group(i)== 772
                c4=c4+1;
                data4(:,:,c4) = trial;
            end
        end
        fold1=floor(size(data1,3)/k);
        fold2=floor(size(data2,3)/k);
        fold3=floor(size(data3,3)/k);
        fold4=floor(size(data4,3)/k);
        
        indtest1 = (iter-1)*fold1+1:iter*fold1;
        indtest2 = (iter-1)*fold2+1:iter*fold2;
        indtest3 = (iter-1)*fold3+1:iter*fold3;
        indtest4 = (iter-1)*fold4+1:iter*fold4;
        
        indtrain1 = 1:size(data1,3);
        indtrain2 = 1:size(data2,3);
        indtrain3 = 1:size(data3,3);
        indtrain4 = 1:size(data4,3);
        
        indtrain1(indtest1)=[];
        indtrain2(indtest2)=[];
        indtrain3(indtest3)=[];
        indtrain4(indtest4)=[];
        
        
        datatrain1= data1(:,:,indtrain1);
        datatrain2= data2(:,:,indtrain2);
        datatrain3= data3(:,:,indtrain3);
        datatrain4= data4(:,:,indtrain4);
        
        datatest1= data1(:,:,indtest1);
        datatest2= data2(:,:,indtest2);
        datatest3= data1(:,:,indtest3);
        datatest4= data2(:,:,indtest4);
        
        
        %%
        [w]= myMulticClassCSP1(datatrain1,datatrain2,datatrain3,datatrain4,1);
        
        %%
        for i=1:size(datatrain1,3)
            x1= datatrain1(:,:,i)';
            [f1] = myfeatureExtraction(x1,w);
            temp1(:,i) = f1;
            
            x2= datatrain2(:,:,i)';
            [f2] = myfeatureExtraction(x2,w);
           temp2(:,i) = f2;
            
            x3= datatrain3(:,:,i)';
            [f3] = myfeatureExtraction(x3,w);
            temp3(:,i) = f3;
            
            x4= datatrain4(:,:,i)';
            [f4] = myfeatureExtraction(x4,w);
            temp4(:,i) = f4;
        end
        featuretrain1=[featuretrain1;temp1];
         featuretrain2=[featuretrain2;temp2];
         featuretrain3=[featuretrain3;temp3];
        featuretrain4=[featuretrain4;temp4];
        
        for i=1:size(datatest1,3)
            x1= datatest1(:,:,i)';
            [f1] = myfeatureExtraction(x1,w);
            temp1(:,i) = f1;
            
            x2= datatest2(:,:,i)';
            [f2] = myfeatureExtraction(x2,w);
            temp2(:,i) = f2;
            
            x3= datatest3(:,:,i)';
            [f3] = myfeatureExtraction(x3,w);
            temp3(:,i) = f3;
            
            x4= datatest4(:,:,i)';
            [f4] = myfeatureExtraction(x4,w);
            temp4(:,i) = f4;
        end
         featuretest1=[featuretest1;temp1];
         featuretest2=[featuretest2;temp2];
         featuretest3=[featuretest3;temp3];
        featuretest4=[featuretest4;temp4];
        
    end
    %% feature selection using fdr
    %         for fn= 1:size(featuretrain1,1)
    %             m1= mean(featuretrain1(fn,:));
    %             m2= mean(featuretrain2(fn,:));
    %             m3= mean(featuretrain3(fn,:));
    %             m4= mean(featuretrain4(fn,:));
    %             s1= var(featuretrain1(fn,:));
    %             s2= var(featuretrain2(fn,:));
    %             s3= var(featuretrain3(fn,:));
    %             s4= var(featuretrain4(fn,:));
    %             fdr(fn) = (((m1-m2)^2) +((m1-m3)^2)+((m1-m4)^2)+((m2-m3)^2)+((m2-m4)^2)+((m3-m4)^2)) / (s1+s2+s3+s4);
    %         end
    %         numf= 4;
    %         [fdr,ind]= sort(fdr,'descend');
    %         sel_ind= ind(1:numf);
    %
    %         featuretrain1=featuretrain1(sel_ind,:);
    %         featuretrain2=featuretrain2(sel_ind,:);
    %         featuretrain3=featuretrain3(sel_ind,:);
    %         featuretrain4=featuretrain4(sel_ind,:);
    %
    %         featuretest1=featuretest1(sel_ind,:);
    %         featuretest2=featuretest2(sel_ind,:);
    %         featuretest3=featuretest3(sel_ind,:);
    %         featuretest4=featuretest4(sel_ind,:);
    
    
    
    %         datatrain= [featuretrain1,featuretrain2,featuretrain3,featuretrain4];
    %         labeltrain= [ones(1,size(featuretrain1,2)), 2* ones(1,size(featuretrain2,2)),3*ones(1,size(featuretrain3,2)),...
    %         4*ones(1,size(featuretrain4,2))];
    %
    % %         datatest= [featuretest1,featuretest2];
    % %         labeltest= [ones(1,size(featuretest1,2)), 2* ones(1,size(featuretest2,2))];
    
    testdata= [featuretest1,featuretest2,featuretest3,featuretest4];
    testlabel=[ones(1,size(featuretest1,2)),...
        2*ones(1,size(featuretest2,2)),...
        3*ones(1,size(featuretest3,2)),...
        4*ones(1,size(featuretest4,2))];
    %         %% train classifier uisng trian data and label
    %         mdl= svmtrain(datatrain',labeltrain);
    %         %% test trained classifier using test data
    %         output= svmclassify(mdl,datatest');
    %         accuracy(iter)= sum(labeltest==output') / numel(output) *100;
    
    %% train classifier using train data and label
    [mdl]= MultiClassSVMtrain2(featuretrain1,featuretrain2,featuretrain3,featuretrain4);
    %% test tained classifir using test data
    [output] = MultiClassSVMclassify2(mdl,testdata);
    C= C+ confusionmat(testlabel,output);
    
    disp(['iteration: ',num2str(iter)])
end
%
%     disp(['total Accuracy of subject ',subject(sbj),': ',num2str(mean(accuracy)),' %'])
%     sbj_accuracy(sbj) = mean(accuracy);
accuracy = sum(diag(C)) / sum(C(:)) *100;
accuracy1 = C(1,1) / sum(C(1,:)) *100;
accuracy2 = C(2,2) / sum(C(2,:)) *100;
accuracy3 = C(3,3) / sum(C(3,:)) *100;
accuracy4 = C(4,4) / sum(C(4,:)) *100;
disp(['total Accuracy: ',num2str(accuracy),' %'])
disp([' Accuracy1: ',num2str(accuracy1),' %'])
disp([' Accuracy2: ',num2str(accuracy2),' %'])
disp([' Accuracy3: ',num2str(accuracy3),' %'])
disp([' Accuracy4: ',num2str(accuracy4),' %'])


% disp(['total Accuracy ',subject(sbj),': ',num2str(accuracy),' %'])
% disp([' Accuracy1 ',subject(sbj),': ',num2str(accuracy1),' %'])
% disp([' Accuracy2',subject(sbj),': ',num2str(accuracy2),' %'])
% disp([' Accuracy3',subject(sbj),': ',num2str(accuracy3),' %'])
% disp([' Accuracy4',subject(sbj),': ',num2str(accuracy4),' %'])
%
% %  sbj_accuracy(sbj) = mean(accuracy);
%
% end
% disp(['total Accuracy of all subject: ',num2str(mean(sbj_accuracy)),' %'])

toc