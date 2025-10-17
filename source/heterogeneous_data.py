# import sys, re, math, time
# import numpy as np
# import pickle
# import pandas as pd
# from rdkit import Chem
# from mol2vec.features import mol2alt_sentence, mol2sentence, MolSentence, DfVec, sentences2vec
# from gensim.models import word2vec

# class DataSet(object):
#     def __init__(self, fpath):
#         self.fpath = fpath

#     def load_all_dataset(self):
#         fpath = self.fpath

#         with open(fpath+"Data_set_all.pkl", 'rb') as f:
#             all_dataset = pickle.load(f, encoding='latin1')

#         return all_dataset

#     def load_folds(self, FLAGS):
#         fpath = FLAGS.dataset_path
#         print("Reading %s start" % fpath)

#         with open(fpath+"train_folds.pkl", 'rb') as f:
#             train_datasets = pickle.load(f, encoding='latin1')
#         with open(fpath+"valid_folds.pkl", 'rb') as f:
#             valid_datasets = pickle.load(f, encoding='latin1')
#         with open(fpath+"test_folds.pkl", 'rb') as f:
#             test_datasets = pickle.load(f, encoding='latin1')

#         return train_datasets, valid_datasets, test_datasets


#     def load_vectors(self, FLAGS,  with_label=True): 
#         fpath = FLAGS.dataset_path	
#         print("Read %s start" % fpath)

#         # Load SMILES data and pre-trained Mol2Vec model
#         with open(fpath+"drugs_mol2vec.pkl", 'rb') as f:
#             smiles_dict = pickle.load(f, encoding='latin1')
        
#         model = word2vec.Word2Vec.load(fpath + 'model_300dim.pkl')

#         # Load official drug list to ensure correct order
#         drug_list = pd.read_csv(fpath + 'Dataset_drug_list.txt', header=None)
        
#         # Convert SMILES to Mol2Vec vectors
#         drug_vectors_list = []
#         for drug_id in drug_list[0]:
#             smiles = smiles_dict[drug_id]
#             mol = Chem.MolFromSmiles(smiles)
#             sentence = MolSentence(mol2alt_sentence(mol, 1))
#             vector = sentences2vec([sentence], model, unseen='UNK')
#             drug_vectors_list.append(vector[0]) # sentences2vec returns a list of vectors

#         # This is now a 2D numpy array with shape (707, 300)
#         drug_vector = np.array(drug_vectors_list)

#         # Load protein vectors as before
#         with open(fpath+"proteins_protvec.pkl", 'rb') as f:
#             pvec = pickle.load(f, encoding='latin1')
        
#         protein_vector = np.array([np.array(item) for item in pvec])

#         DTI = pickle.load(open(fpath + "Dataset_drug_protein.pkl","rb"), encoding='latin1')
#         DDI = pickle.load(open(fpath + "Dataset_drug_drug.pkl","rb"), encoding='latin1')
#         DSIE = pickle.load(open(fpath + "Dataset_drug_se.pkl","rb"), encoding='latin1')   
#         DDIS = pickle.load(open(fpath + "Dataset_drug_disease.pkl","rb"), encoding='latin1')
#         PPI = pickle.load(open(fpath + "Dataset_protein_protein.pkl","rb"), encoding='latin1')
#         PSIM = pickle.load(open(fpath + "Dataset_protein_similarity.pkl","rb"), encoding='latin1')
#         PDIS = pickle.load(open(fpath + "Dataset_protein_disease.pkl","rb"), encoding='latin1')

#         return drug_vector, protein_vector, DTI, DDI, DSIE, DDIS, PPI, PSIM, PDIS


import sys, re, math, time
import numpy as np
import pickle
import pandas as pd
from rdkit import Chem
# MolSentence, mol2alt_sentence 등 필요한 함수 임포트
from mol2vec.features import mol2alt_sentence, MolSentence 
from gensim.models import word2vec
import os


# --- 경고 메시지 비활성화 코드 추가 위치 ---
import warnings
from rdkit import RDLogger

# RDKit Deprecation 경고 메시지 숨기기
RDLogger.DisableLog('rdApp.*')  
warnings.filterwarnings("ignore", category=DeprecationWarning)
# ---------------------------------------------

# --- 설정 변수 및 Gensim 4.x 호환 함수 ---
SMILES_VECTOR_SIZE = 300 
# !!! 이 경로를 다운로드한 'model_300dim.pkl' 파일의 실제 경로로 수정하십시오 !!!
MOL2VEC_MODEL_PATH_SUFFIX = 'model_300dim.pkl' 

PROTVEC_SIZE = 100
PROTVEC_MODEL_PATH_SUFFIX = 'protVec_100d_3grams.csv'

def sentences_to_vectors_g4(sentences, model_wv, unseen='UNK', avg_words=True):
    """Gensim 4.x 버전과 호환되도록 Mol2vec 벡터 생성 로직을 재구현한 함수"""
    
    # Gensim 4.x 호환 API 사용: .vocab 대신 .key_to_index 사용
    keys = set(model_wv.key_to_index.keys()) 

    # Determine the vector for unseen words
    if unseen in model_wv.key_to_index:
        unseen_vector = model_wv[unseen]
    else:
        unseen_vector = np.zeros(model_wv.vector_size) 
    
    vectorized_sentences = []
    
    for sentence in sentences:
        word_vectors = []
        for word in sentence:
            if word in keys:
                word_vectors.append(model_wv[word])
            elif unseen != 'none':
                word_vectors.append(unseen_vector)

        if len(word_vectors) == 0:
            vectorized_sentences.append(np.zeros(model_wv.vector_size))
        elif avg_words:
            vectorized_sentences.append(np.mean(word_vectors, axis=0))
        else:
            vectorized_sentences.append(np.sum(word_vectors, axis=0))
            
    return np.array(vectorized_sentences)

def protein_sequence_to_protvec(sequence, kmer_to_vector_map):
    """Protvec 변환을 수행하는 함수 """
    # Protvec은 3-gram을 사용하며, 일반적으로 3가지 쉬프트(Shift)된 목록을 만듭니다.
    sequence = sequence.upper()
    vectors = []
    
    # 3-gram k-mer 생성 및 벡터 합산 (가장 단순한 버전)
    for i in range(len(sequence) - 2):
        kmer = sequence[i:i+3]
        if kmer in kmer_to_vector_map:
            vectors.append(kmer_to_vector_map[kmer])
        # else: Unseen K-mer는 무시하거나 0 벡터를 사용합니다.

    if not vectors:
        return np.zeros(PROTVEC_SIZE)
        
    # 모든 k-mer 벡터의 평균을 단백질 벡터로 사용
    return np.mean(vectors, axis=0)


class DataSet(object):
    def __init__(self, fpath):
        self.fpath = fpath

    def load_all_dataset(self, FLAGS): # <--- 1. FLAGS 인수를 추가합니다.
        fpath = FLAGS.dataset_path      # <--- 2. 파일 경로를 FLAGS에서 가져옵니다.

        with open(fpath+"Data_set_all.pkl", 'rb') as f:
            all_dataset = pickle.load(f, encoding='latin1')

        return all_dataset

    # def load_all_dataset(self):
    #     fpath = self.fpath

    #     with open(fpath+"Data_set_all.pkl", 'rb') as f:
    #         all_dataset = pickle.load(f, encoding='latin1')

    #     return all_dataset

    def load_folds(self, FLAGS):
        """교차 검증용 fold 데이터셋을 불러온다"""
        # The 'folds' directory is a sibling of the inner 'data' directory.
        fpath = '../data/folds/'
        
        fold_id = FLAGS.train_valid_test_fold
        print("Reading folds from %s with fold_id %s" % (fpath, fold_id))

        with open(fpath + f"train_fold_{fold_id}.pkl", 'rb') as f:
            train_datasets = pickle.load(f, encoding='latin1')
        with open(fpath + f"valid_fold_{fold_id}.pkl", 'rb') as f:
            valid_datasets = pickle.load(f, encoding='latin1')
        with open(fpath + f"test_fold_{fold_id}.pkl", 'rb') as f:
            test_datasets = pickle.load(f, encoding='latin1')

        return train_datasets, valid_datasets, test_datasets


    def load_vectors(self, FLAGS,  with_label=True): 
        fpath = FLAGS.dataset_path  
        print("Read %s start" % fpath)

        # 1. Load SMILES data
        with open(fpath+"drugs_mol2vec.pkl", 'rb') as f:
            smiles_dict = pickle.load(f, encoding='latin1')
        
        # 2. Load Mol2Vec model (Word2Vec object)
        model_path = fpath + MOL2VEC_MODEL_PATH_SUFFIX
        try:
            model = word2vec.Word2Vec.load(model_path)
            model_wv = model.wv # Gensim 4.x에서 KeyedVectors 객체 획득
        except Exception as e:
            print(f"Mol2Vec 모델 로드 실패: {e}")
            raise FileNotFoundError(f"모델 파일 '{MOL2VEC_MODEL_PATH_SUFFIX}'이(가) '{fpath}'에 있는지 확인하십시오.")
        
        # 3. Load official drug list to ensure correct order
        try:
             drug_list = pd.read_csv(fpath + 'Dataset_drug_list.txt', header=None)
        except Exception:
             print("Warning: 'Dataset_drug_list.txt' 로드 실패. 딕셔너리 키 순서 사용.")
             drug_ids_in_order = list(smiles_dict.keys())
        else:
             # 데이터프레임의 첫 번째 열(Drug ID)을 리스트로 사용
             drug_ids_in_order = drug_list[0].tolist()

        # 4. Convert SMILES to Mol2Vec vectors (Gensim 4.x compatible logic)
        drug_vectors_list = []
        
        for drug_id in drug_ids_in_order:
            smiles = smiles_dict.get(drug_id)
            if smiles is None:
                 # 리스트에 있지만 SMILES 딕셔너리에 없는 경우 처리
                 drug_vectors_list.append(np.zeros(SMILES_VECTOR_SIZE))
                 continue

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                # 유효하지 않은 SMILES 처리: 0 벡터 사용
                print(f"Warning: Invalid SMILES for {drug_id}. Using zero vector.")
                vector = np.zeros(SMILES_VECTOR_SIZE)
            else:
                # Mol2vec 문장 생성
                sentence = mol2alt_sentence(mol, 1)
                
                # Gensim 4.x 호환 함수 사용
                vector_array = sentences_to_vectors_g4([sentence], model_wv, unseen='UNK', avg_words=True)
                vector = vector_array[0] # 1D 벡터 추출

            drug_vectors_list.append(vector) 

        # Final 2D array of drug features (N x 300)
        dvec = np.array(drug_vectors_list)
        
        # 5. Load protein vectors 
        with open(fpath+"proteins_protvec.pkl", 'rb') as f:
            pvec_loaded = pickle.load(f, encoding='latin1')
        
        # Protvec 가중치(csv) 로드하고 룩업 테이블 생성하기
        protvec_df = pd.read_csv(fpath + PROTVEC_MODEL_PATH_SUFFIX, index_col=0)

        try:
            # ProtVec 파일은 일반적으로 헤더가 없고, 공백 또는 탭으로 구분됩니다.
            protvec_df = pd.read_csv(
                fpath + PROTVEC_MODEL_PATH_SUFFIX, 
                sep='\s+',            # 공백이나 탭을 구분자로 사용
                header=None,          # 헤더 없음 가정
                index_col=0,          # 첫 번째 열(k-mer)을 인덱스로 사용
                skiprows=1,           # <-- 추가: 첫 번째 행(숨겨진 헤더)을 건너뜁니다.
                engine='python'       
            )
            # 불필요한 NaN 열이 있다면 제거하고, 데이터를 실수형으로 변환합니다.
            protvec_df = protvec_df.dropna(axis=1, how='all').astype(float)
            
        except Exception as e:
             # 로딩 실패 시 에러 재발생
             raise RuntimeError(f"ProtVec CSV 파일 로드 실패. 파일 경로 '{fpath + PROTVEC_MODEL_PATH_SUFFIX}'와 구분자(쉼표 vs 공백/탭)를 확인하십시오: {e}")

        # 그리고 딕셔너리 형태로 변환
        kmer_to_vector_map = protvec_df.apply(np.array, axis=1).to_dict()

        # 단백질 서열 to Protvec 변환 수행
        protein_vectors_list = []
        for seq_data in pvec_loaded:
            protein_sequence = seq_data
            vector = protein_sequence_to_protvec(protein_sequence, kmer_to_vector_map)
            protein_vectors_list.append(vector)

        # pvec를 최종 2차원 NumPy 배열로 만듦
        pvec = np.array(protein_vectors_list)

        # Return drug_vector as a list of 1D arrays (for compatibility with existing code structure)
        drug_vector = [row for row in dvec]
        protein_vector = [np.array(item) for item in pvec]

        # 6. Load interaction data
        DTI = pickle.load(open(fpath + "Dataset_drug_protein.pkl","rb"), encoding='latin1')
        DDI = pickle.load(open(fpath + "Dataset_drug_drug.pkl","rb"), encoding='latin1')
        DSIE = pickle.load(open(fpath + "Dataset_drug_se.pkl","rb"), encoding='latin1')   
        DDIS = pickle.load(open(fpath + "Dataset_drug_disease.pkl","rb"), encoding='latin1')
        PPI = pickle.load(open(fpath + "Dataset_protein_protein.pkl","rb"), encoding='latin1')
        PSIM = pickle.load(open(fpath + "Dataset_protein_similarity.pkl","rb"), encoding='latin1')
        PDIS = pickle.load(open(fpath + "Dataset_protein_disease.pkl","rb"), encoding='latin1')

        return drug_vector, protein_vector, DTI, DDI, DSIE, DDIS, PPI, PSIM, PDIS


