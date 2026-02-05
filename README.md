# Generative AI Assignment 1

Comprehensive report and reproducible notebooks for three generative modeling tasks: CIFAR-10 image classification with CNNs, next-word prediction on Tiny Shakespeare with RNNs, and autoregressive image modeling with PixelCNN/PixelRNN variants.

## Repository Structure
- q1_cifar10_cnn.ipynb — CIFAR-10 CNN experiments and analysis
- q2_shakespeare_rnn.ipynb — Tiny Shakespeare RNN language modeling and ablations
- q3_pixelrnn_suite.ipynb — PixelCNN, Row LSTM, and Diagonal BiLSTM implementations on CIFAR-10


## Question 1 — CIFAR-10 CNN
- Dataset: CIFAR-10 (50k train / 10k test), images 32x32x3.
- Baseline model (LR=0.001, batch=32, filters=32, layers=3): Accuracy 0.8028, Precision 0.8018, Recall 0.8028, F1 0.8011.
- Key ablations (one factor at a time):
  - Learning rate: 0.0001→0.7550 acc, 0.001→0.7916, 0.01→0.5603.
  - Batch size: 16→0.7897 acc, 32→0.7963, 64→0.7848.
  - Filters: 16→0.7536 acc, 32→0.7873, 64→0.8047.
  - Layers: 3→0.7947 acc, 5→0.8262, 7→0.8005.
- Optimized model (LR=0.001, batch=32, filters=64, layers=5): Accuracy 0.8444, Precision 0.8483, Recall 0.8444, F1 0.8443. Accuracy improved ~5.2% vs baseline.

## Question 2 — Tiny Shakespeare RNN
- Dataset: karpathy/tiny shakespeare; sequences length 20, split 188,850 train / 47,213 val, batch 32.
- Base architecture: 2-layer LSTM, embed dim 128, hidden 256, dropout 0.3; vocab 4,466; ~2.64M params.
- Base performance: Train loss 2.2174 (PPL 9.18, Acc 0.4822); Val loss 2.3403 (PPL 10.38, Acc 0.4579).
- Ablations (best perplexity bolded):
  - Larger hidden size (512, 2 layers, 0.3): PPL 4.28, Acc 0.6723 **best**.
  - More layers (256, 3 layers, 0.3): PPL 17.08, Acc 0.3647.
  - Less dropout (256, 2 layers, 0.1): PPL 8.56, Acc 0.5091.
- Sample generation seeds: “to be or not to”, “romeo wherefore art thou”, “fair is foul and” included in notebook outputs.

## Question 3 — PixelCNN / PixelRNN on CIFAR-10
- Models: PixelCNN (masked conv), Row LSTM, Diagonal BiLSTM.
- Parameter counts: PixelCNN 224,832; Row LSTM 1,640,512; Diagonal BiLSTM (dependent on config; not finalized).
- Final training/validation metrics (loss / bits-per-dimension):
  - PixelCNN: Train 5.343 / 7.716; Val 5.335 / 7.698.
  - Row LSTM: Train 5.359 / 7.768; Val 5.363 / 7.772.
  - Diagonal BiLSTM: Train 5.452 / 7.866; Val 5.451 / 7.864.
- Observations: PixelCNN converged fastest despite fewer params; recurrent variants could improve with longer training or tuned hyperparameters.

