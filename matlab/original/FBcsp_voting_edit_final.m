clc
clear
close all
tic
% data train
subject= ['1','2','3','4','5','6','7','8','9'];
for sbj=1:size(subject,2)
    filename= ['dataset\A0',subject(sbj),'T.gdf'];
    % filename= ['dataset\A09T.gdf'];
    [s_t,h] = sload(filename);
    fs=250;
    % data test
    filename= ['dataset\A0',subject(sbj),'E.gdf'];
    % filename= ['dataset\A09E.gdf'];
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
        band_train = filtfilt(b,a,s_t(:,1:22));
        band_test = filtfilt(b,a,s_e(:,1:22));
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
        
        for i=reshape(find(ismember(groupt,769:772)),1,[])
            ind = post(i) + round(0.5*fs) + (0:2*fs-1);
            trial = band_train(ind,:);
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
        % filename= ['true_labels\A09E.mat'];
        label= load(filename);
        type=label.classlabel;
        
        for i=reshape(find(groupe == 783),1,[])
            ind = pose(i) + round(0.5*fs) + (0:2*fs-1);
            trial = band_test(ind,:);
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
    % ---------------------------------------------------------------------------
    % feature selection
    % numf=10;
    % [Score, MInormalized] = mi(traindata',trainlabel');
    % [Score,ind]= sort(Score,'descend');
    % traindata= traindata(ind(1:numf,:));
    % testdata=  testdata(ind(1:numf,:));
    %% feature selection
    % step 1: remove bad features using MI(filter)
    [score] = myMI(traindata,trainlabel);
    [score,ind]= sort(score,'descend');
    % Keep the 36 highest-ranked training features.
    indx = ind(1:min(36,numel(ind)));
    traindata= traindata(indx,:);
    testdata=  testdata(indx,:);
    % --------------------------------------------------------------------------------
    % with matlab
    
    % % train classifier using train data and label
    % % [mdl]= MultiClassSVMtrain2(featuretrain1,featuretrain2,featuretrain3,featuretrain4);
    % %% test tained classifir using test data
    % % [output] = MultiClassSVMclassify2(mdl,testdata);
    % t = templateTree('MaxNumSplits',5);
    % Mdl = fitcensemble(traindata',trainlabel,'Method','AdaBoostM2','Learners',t);
    % % Mdl = fitensemble(traindata',trainlabel,'AdaBoostM2',200,'tree');
    % % t = templateKNN('NumNeighbors',3,'Standardize',1);
    % % Mdl = fitcensemble(traindata',trainlabel,'Method','Subspace','Learners',t);
    % % Mdl = fitensemble(traindata',trainlabel,'AdaBoostM2',200,'discriminant');
    % [output] = predict(Mdl,testdata')';
    % --------------------------------------------------------------------------------
    %% step 2: train calssifier using train data & train label
    
    mdl1= fitcknn(traindata',trainlabel,'NumNeighbors',5);
    mdl2= fitcdiscr(traindata',trainlabel);
%     mdl3= MultiClassSVMtrain2(featuretrain1,featuretrain2,featuretrain3,featuretrain4);
    %     mdl3= fitcnb(traindata',trainlabel);
    mdl3= fitctree(traindata',trainlabel, 'MaxNumSplits',5000);
%     %         mdl5= fitcdiscr(traindata',trainlabel,'OptimizeHyperparameters','auto',...
%     'HyperparameterOptimizationOptions',...
%         struct('AcquisitionFunctionName','expected-improvement-plus'));
%     mdl5= fitcdiscr(traindata',trainlabel,'DiscrimType','diaglinear');
    mdl4 = fitcecoc(traindata',trainlabel(:),'Learners', ...
        templateSVM('KernelFunction','linear','Standardize',true));
    %% step 2:test trained classifier using test data
    P(1,:)= predict(mdl1,testdata');
    P(2,:)= predict(mdl2,testdata');
    %P(3,:)= predict(mdl3,testdata');
%     P(3,:) = MultiClassSVMclassify2(mdl3,testdata1);
%     P(3,:)= predict(mdl4,testdata');
    P(3,:)= predict(mdl3,testdata');
    P(4,:) = predict(mdl4,testdata')';
    %% voting : combine votes
    userlabel=unique(trainlabel);
    output = myMejorityVoting(P,userlabel);
    
    disp(['output: ',num2str(output)])
    
    C= confusionmat(testlabel,output)
    
    accuracytotal = sum(diag(C)) / sum(C(:));
    accuracy1 = C(1,1) / sum(C(1,:)) *100;
    accuracy2 = C(2,2) / sum(C(2,:)) *100;
    accuracy3 = C(3,3) / sum(C(3,:)) *100;
    accuracy4 = C(4,4) / sum(C(4,:)) *100;
    chance = (sum(C,2)' * sum(C,1)') / sum(C(:))^2;
    kappa = (accuracytotal-chance)/(1-chance);
    disp(['total Accuracy: ',num2str(accuracytotal*100),' %'])
    disp(['kappa :',num2str(kappa)])
    disp([' Accuracy1: ',num2str(accuracy1),' %'])
    disp([' Accuracy2: ',num2str(accuracy2),' %'])
    disp([' Accuracy3: ',num2str(accuracy3),' %'])
    disp([' Accuracy4: ',num2str(accuracy4),' %'])
    
    toc
end
