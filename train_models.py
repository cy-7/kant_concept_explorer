# train_models.py
import os
import re
import nltk
import gensim
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# NLTK资源下载（仅首次运行时需要）
def download_nltk_resources():
    logging.info("Downloading NLTK resources...")
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        logging.info("NLTK resources downloaded successfully.")
    except Exception as e:
        logging.warning(f"Error downloading NLTK resources: {e}")
        logging.info("Continuing without NLTK resources...")

# 文本预处理函数
def preprocess_text(file_path):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))  # 假设使用英文译本
    
    # 按句子分割（更标准的方法）
    sentences = []
    # 重新读取原文分句
    with open(file_path, 'r', encoding='utf-8') as f:
        original_text = f.read()
    raw_sentences = nltk.sent_tokenize(original_text)
    for sent in raw_sentences:
        sent = sent.lower()
        sent = re.sub(r'[^a-z\s]', '', sent)
        tokens = word_tokenize(sent)
        processed_tokens = [lemmatizer.lemmatize(word) for word in tokens 
                           if word not in stop_words and len(word) > 2]
        if processed_tokens:
            sentences.append(processed_tokens)
    return sentences

def main():
    logging.info("Starting model training process...")
    # 检查并下载NLTK资源
    download_nltk_resources()
    
    DATA_DIR = 'data'
    MODEL_DIR = 'models'
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        logging.info(f"Created directory: {MODEL_DIR}")
    
    corpora_files = {
        'Critique of Pure Reason (KrV)': 'kant_krv.txt',
        'Critique of Practical Reason (KpV)': 'kant_kpv.txt',
        'Critique of Judgment (KU)': 'kant_ku.txt'
    }
    
    for key, filename in corpora_files.items():
        file_path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(file_path):
            logging.warning(f"File not found: {file_path}. Skipping.")
            logging.warning(f"Please add {filename} to the data directory.")
            continue
        logging.info(f"Processing {filename}")
        sentences = preprocess_text(file_path)
        if not sentences:
            logging.warning(f"No valid sentences found in {filename}. Skipping.")
            continue
        logging.info(f"Training Word2Vec model for {key}")
        # 训练Word2Vec模型（使用合理的默认参数）
        model = gensim.models.Word2Vec(
            sentences=sentences,
            vector_size=100,  # 向量维度
            window=5,         # 上下文窗口大小
            min_count=5,      # 忽略词频低于5的词
            workers=4         # 使用4个核心进行训练
        )
        model_save_path = os.path.join(MODEL_DIR, f"{key.replace(' ', '_')}_model")
        model.save(model_save_path)
        logging.info(f"Model for {key} saved to {model_save_path}")
    
    logging.info("Model training process finished.")

if __name__ == "__main__":
    main()

