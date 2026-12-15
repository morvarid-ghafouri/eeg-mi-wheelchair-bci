clc
clear
close all
% 
load indx_selection_Knn
load indx_selection_SVM
load indx_selection_LDA
K=5;
% data train
subject= ['1','2','3','4','5','6','7','8','9'];
for sbj=1:size(subject,2)
        filename= ['dataset\A0',subject(sbj),'T.gdf'];
% filename= ['dataset\A01T.gdf'];
[s_t,h] = sload(filename);
fs=250;
% data test
filename= ['dataset\A0',subject(sbj),'E.gdf'];
% filename= ['dataset\A01E.gdf'];
[s_e,g] = sload(filename);
%% remove missing value
indx= find( isnan(s_t));
s_t(indx) = 0;

indx= find( isnan(s_e));
s_e(indx) = 0;

featuretest1= [];
featuretest2 = [];
featuretest3= [];
featuretest4 = [];
featuretrain1= [];
featuretrain2= [];
featuretrain3= [];
featuretrain4= [];
%% band pass filtering to extract mu and beta rythms from original eeg signal
Fs=250;
bands=[4:4:36;8:4:40];

for bn= 1:size(bands,2)
    wn= bands(:,bn);
    %% step 2:  band pass filtering to get beta and mu band information
    [b,a]=butter(3,[wn']/(Fs/2),'bandpass');
    s_t= filtfilt(b,a,s_t(:,1:22));
    s_e= filtfilt(b,a,s_e(:,1:22));
    %%
    groupt = h.EVENT.TYP;
    post= h.EVENT.POS;
    durationt = h.EVENT.DUR;
    c1=0;
    c2=0;
    c3=0;
    c4=0;
    
    groupe = g.EVENT.TYP;
    pose= g.EVENT.POS;
    duratione = g.EVENT.DUR;
    c5=0;
    c6=0;
    c7=0;
    c8=0;
    c9=0;
    
    for i=1:length(groupt)
        ind= post(i): post(i) + durationt(i)-1;
        trial = s_t(ind,:);
        if groupt(i) == 769
            c1= c1+1;
            traindata1(:,:,c1) = trial;
        elseif groupt(i) == 770
            c2= c2+1;
            traindata2(:,:,c2) = trial;
        elseif groupt(i) == 771
            c3= c3+1;
            traindata3(:,:,c3) = trial;
        elseif groupt(i) == 772
            c4= c4+1;
            traindata4(:,:,c4) = trial;
        end
    end
    
    filename= ['true_labels\A0',subject(sbj),'E.mat'];
%     filename= ['true_labels\A01E.mat'];
    label= load(filename);
    type=label.classlabel;
    
    for i=1:length(groupe)
        ind= pose(i): pose(i) + duratione(i)-1;
        trial = s_e(ind,:);
        %     768 = start of a trial
        %       783 = unknown trial
        if groupe(i) == 783
            c5= c5+1;
            testdata5(:,:,c5) = trial;
            %         which class?
            if type(c5) == 1
                c6= c6+1;
                testdata1(:,:,c6) = trial;
            elseif type(c5) == 2
                c7= c7+1;
                testdata2(:,:,c7) = trial;
            elseif type(c5) == 3
                c8= c8+1;
                testdata3(:,:,c8) = trial;
            elseif type(c5) == 4
                c9= c9+1;
                testdata4(:,:,c9) = trial;
                
            end
            
        end
    end
    
    
    [w]= myMulticClassCSP1(traindata1,traindata2,traindata3,traindata4,1);
%      [w]= myMulticClassOPTCSP2(traindata1,traindata2,traindata3,traindata4);
    for i=1:size(traindata1,3)
        x1= traindata1(:,:,i)';
        [f1] = myfeatureExtraction(x1,w);
        temp1(:,i) = f1;
        
        x2= traindata2(:,:,i)';
        [f2] = myfeatureExtraction(x2,w);
        temp2(:,i) = f2;
        
        x3= traindata3(:,:,i)';
        [f3] = myfeatureExtraction(x3,w);
        temp3(:,i) = f3;
        
        x4= traindata4(:,:,i)';
        [f4] = myfeatureExtraction(x4,w);
        temp4(:,i) = f4;
    end
    featuretrain1=[featuretrain1;temp1];
    featuretrain2=[featuretrain2;temp2];
    featuretrain3=[featuretrain3;temp3];
    featuretrain4=[featuretrain4;temp4];
    
    for i=1:size(testdata1,3)
        x1= testdata1(:,:,i)';
        [f1] = myfeatureExtraction(x1,w);
        temp1(:,i) = f1;
        
        x2= testdata2(:,:,i)';
        [f2] = myfeatureExtraction(x2,w);
        temp2(:,i) = f2;
        
        x3= testdata3(:,:,i)';
        [f3] = myfeatureExtraction(x3,w);
        temp3(:,i) = f3;
        
        x4= testdata4(:,:,i)';
        [f4] = myfeatureExtraction(x4,w);
        temp4(:,i) = f4;
    end
    featuretest1=[featuretest1;temp1];
    featuretest2=[featuretest2;temp2];
    featuretest3=[featuretest3;temp3];
    featuretest4=[featuretest4;temp4];
    
end
traindata= [featuretrain1,featuretrain2,featuretrain3,featuretrain4];
trainlabel=[ones(1,size(featuretrain1,2)),...
    2*ones(1,size(featuretrain2,2)),...
    3*ones(1,size(featuretrain3,2)),...
    4*ones(1,size(featuretrain4,2))];

testdata= [featuretest1,featuretest2,featuretest3,featuretest4];
testlabel=[ones(1,size(featuretest1,2)),...
    2*ones(1,size(featuretest2,2)),...
    3*ones(1,size(featuretest3,2)),...
    4*ones(1,size(featuretest4,2))];

%% feature selection

% numf=17;
% [score] = myMI(traindata,trainlabel);
% [score,ind]= sort(score,'descend');
% % step 2: select best feature vector using sffs(wrapper)
% indx= 1:size(traindata,1);
% indx(ind(end-25:end))=[];
% traindata= traindata(indx,:);
% testdata=  testdata(indx,:);

% my code
numf=30;
traindatasvm= traindata(selsvm(1:numf),:);
testdatasvm= testdata(selsvm(1:numf),:);

div=0.5;
num= round(div* size(traindatasvm,2));
indx= randperm(size(traindatasvm,2));
datavalidsvm= traindatasvm(:,indx(num+1:end));
dvalidsvm= trainlabel(indx(num+1:end));

traindatasvm= traindatasvm(:,indx(1:num));
trainlabelsvm=  trainlabel(indx(1:num));
% ---------------------------------------------
numf=30;
traindataknn= traindata(selknn(1:numf),:);
testdataknn= testdata(selknn(1:numf),:);

div=0.5;
num= round(div* size(traindataknn,2));
indx= randperm(size(traindataknn,2));
datavalidknn= traindataknn(:,indx(num+1:end));
dvalidknn= trainlabel(indx(num+1:end));

traindataknn= traindataknn(:,indx(1:num));
trainlabelknn=  trainlabel(indx(1:num));
% ---------------------------------------
numf=30;
traindatalda= traindata(sellda(1:numf),:);
testdatalda= testdata(sellda(1:numf),:);

div=0.5;
num= round(div* size(traindatalda,2));
indx= randperm(size(traindatalda,2));
datavalidlda= traindatalda(:,indx(num+1:end));
dvalidlda= trainlabel(indx(num+1:end));

traindatalda= traindatalda(:,indx(1:num));
trainlabellda=  trainlabel(indx(1:num));
% -------------------------------------
%% step 2: train calssifier using train data & train label
% stacking : first level training
mdl1= fitcknn(traindataknn',trainlabelknn,'NumNeighbors',3);
mdl2= MultiClassSVMtrain2(featuretrain1(selsvm(1:numf),:),featuretrain2(selsvm(1:numf),:),featuretrain3(selsvm(1:numf),:),featuretrain4(selsvm(1:numf),:));
mdl3= fitcdiscr(traindatalda',trainlabellda);
% mdl4= fitcnb(traindata',trainlabel);
% mdl5= fitctree(traindata',trainlabel);
%% second level training
Xtrain(1,:)= predict(mdl1,datavalidknn');
Xtrain(2,:)= MultiClassSVMclassify22(mdl2,datavalidsvm);
Xtrain(3,:)= predict(mdl3,datavalidlda');
%     Xtrain(4,:)= predict(mdl4,datavalid');
%     Xtrain(5,:)= predict(mdl4,datavalid');

mdl = mySLPtrainR(Xtrain,dvalidsvm);

%% step 3:test trained classifier using test data
P(1,:)= predict(mdl1,testdataknn');
P(2,:)= MultiClassSVMclassify2(mdl2,testdatasvm);
P(3,:)= predict(mdl3,testdatalda');
%     P(4,:)= predict(mdl4,testdata');
%     P(5,:)= predict(mdl4,testdata');
%% weighted voting : combine votes
output = mySLPtestR(mdl,P);
output = round(output);



%% step 4: validation
C= confusionmat(testlabel,output);
Totalaccuracy=  sum(diag(C)) / sum(C(:));
accuracy1= C(1,1) / sum(C(1,:)) *100;
accuracy2= C(2,2) / sum(C(2,:)) *100;
accuracy3= C(3,3) / sum(C(3,:)) *100;
accuracy4 = C(4,4) / sum(C(4,:)) *100;
kappa= (Totalaccuracy-0.2)/(1-0.2);
%     Ct= Ct+C;

C
disp(['total Accuracy: ',num2str(Totalaccuracy *100) ,'%'])
disp(['accuracy1: ',num2str(accuracy1) ,'%'])
disp(['accuracy2: ',num2str(accuracy2) ,'%'])
disp(['accuracy3: ',num2str(accuracy3) ,'%'])
disp(['accuracy4: ',num2str(accuracy4) ,'%'])
disp(['kappa: ',num2str(kappa) ,'%'])

end




