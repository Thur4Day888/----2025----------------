# 引入所需的库
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  
import numpy as np
import glob
import os  
import json
from datetime import datetime

# 模型保存相关配置
MODEL_SAVE_PATH = "./predictive_model.h5"
checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=MODEL_SAVE_PATH,
    monitor='val_acc',  
    save_best_only=True,  # 仅保留val_acc最大的模型
    save_weights_only=False,  
    verbose=1 
)

def build_model(num_classes=4, input_shape=(128, 128, 3), training_mode=True):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, (3, 3), input_shape=input_shape, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        
        tf.keras.layers.Dropout(0.2 if training_mode else 0.0),  
        
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        
        tf.keras.layers.Dropout(0.3 if training_mode else 0.0),  
        
        tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        
        tf.keras.layers.Dropout(0.4 if training_mode else 0.0),  
        
        tf.keras.layers.Conv2D(512, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.GlobalAveragePooling2D(),
        
        tf.keras.layers.Dropout(0.5 if training_mode else 0.0),  
        tf.keras.layers.Dense(1024, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5 if training_mode else 0.0),  
        tf.keras.layers.Dense(num_classes)  
    ])
    
    if training_mode:
        initial_learning_rate = 0.0001
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=initial_learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['acc']
        )
    else:
        # 预测模式
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['acc']
        )
    
    return model

def calculate_metrics(true_labels, predictions, num_classes):
    # 初始化混淆矩阵
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    
    # 填充混淆矩阵
    for true_idx, pred_idx in zip(true_labels, predictions):
        confusion_matrix[true_idx][pred_idx] += 1
    
    # 计算每类指标
    precision_per_class = np.zeros(num_classes)
    recall_per_class = np.zeros(num_classes)
    f1_per_class = np.zeros(num_classes)
    support_per_class = np.zeros(num_classes, dtype=int)
    
    for i in range(num_classes):
        # 真实标签为i的样本数
        support_per_class[i] = np.sum(true_labels == i)
        
        # TP
        tp = confusion_matrix[i][i]
        
        # (FP
        fp = np.sum(confusion_matrix[:, i]) - tp
        
        # FN
        fn = np.sum(confusion_matrix[i, :]) - tp
        
        # 计算精确率、召回率、F1
        if tp + fp > 0:
            precision_per_class[i] = tp / (tp + fp)
        else:
            precision_per_class[i] = 0.0
            
        if tp + fn > 0:
            recall_per_class[i] = tp / (tp + fn)
        else:
            recall_per_class[i] = 0.0
            
        if precision_per_class[i] + recall_per_class[i] > 0:
            f1_per_class[i] = 2 * (precision_per_class[i] * recall_per_class[i]) / (precision_per_class[i] + recall_per_class[i])
        else:
            f1_per_class[i] = 0.0
    
    # 计算加权平均指标
    total_samples = len(true_labels)
    precision_weighted = np.sum(precision_per_class * support_per_class) / total_samples
    recall_weighted = np.sum(recall_per_class * support_per_class) / total_samples
    f1_weighted = np.sum(f1_per_class * support_per_class) / total_samples
    
    # 计算宏平均指标
    precision_macro = np.mean(precision_per_class)
    recall_macro = np.mean(recall_per_class)
    f1_macro = np.mean(f1_per_class)
    
    # 计算整体准确率
    accuracy = np.sum(predictions == true_labels) / len(predictions)
    
    return {
        'accuracy': accuracy,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'support_per_class': support_per_class,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'confusion_matrix': confusion_matrix
    }

if __name__ == "__main__":
    try:
        # 检查模型是否存在 
        if os.path.exists(MODEL_SAVE_PATH):
            print(f"\n检测到已保存的模型文件：{MODEL_SAVE_PATH}")
            print("正在加载模型...")
            LABEL_NAMES = ["cataract", "diabetic_retinopathy","glaucoma", "normal"]    # 需要确保这里的类别顺序、名称和训练时完全匹配
            label_to_index = {name: i for i, name in enumerate(LABEL_NAMES)}
            index_to_label = {i: name for i, name in enumerate(LABEL_NAMES)}
            
            # 加载模型
            try:
                model = build_model(num_classes=4, training_mode=False)
                model.load_weights(MODEL_SAVE_PATH)
                print("模型加载完成！")
            except Exception as e:
                print(f"\n模型加载失败：{str(e)}")
                print("提示：请确保模型文件未损坏，且模型结构和训练时一致")
                input("\n按回车键退出...")
                exit()
            
            # 图片预处理函数（添加数据增强，用于预测时的测试）
            def preprocess_image(img_path, augment=False):
                if not os.path.exists(img_path):
                    raise FileNotFoundError(f"图片文件不存在：{img_path}")       
                image = tf.io.read_file(img_path)
                image = tf.image.decode_image(image, channels=3, expand_animations=False)
                image = tf.image.resize(image, [128, 128])
                image = tf.cast(image, tf.float32) / 255.0
                
                # 可选的数据增强（用于测试模型鲁棒性）
                if augment:
                    # 随机水平翻转
                    if tf.random.uniform(()) > 0.5:
                        image = tf.image.flip_left_right(image)
                    # 随机亮度调整
                    image = tf.image.random_brightness(image, max_delta=0.1)
                    # 随机对比度调整
                    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
                
                return image
            
            # 增强的预测函数
            def predict_with_tta(img_path, num_augmentations=5):
                predictions = []
                
                # 原始图像
                img_tensor = preprocess_image(img_path, augment=False)
                img_tensor = tf.expand_dims(img_tensor, axis=0)
                pred = model.predict(img_tensor, verbose=0)
                predictions.append(pred[0])
                
                # 增强后的图像
                for i in range(num_augmentations-1):
                    img_tensor = preprocess_image(img_path, augment=True)
                    img_tensor = tf.expand_dims(img_tensor, axis=0)
                    pred = model.predict(img_tensor, verbose=0)
                    predictions.append(pred[0])
                
                # 平均所有预测结果
                avg_prediction = np.mean(predictions, axis=0)
                return avg_prediction
            
            # 快速评估函数（不使用sklearn）
            def quick_evaluation(test_dir):
 
                print(f"\n正在从 '{test_dir}' 加载测试数据...")
                
                # 收集测试数据
                all_paths = []
                all_labels = []
                
                for category in LABEL_NAMES:
                    cat_dir = os.path.join(test_dir, category)
                    if os.path.exists(cat_dir):
                        img_files = []
                        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                            img_files.extend(glob.glob(os.path.join(cat_dir, ext)))
                        
                        if img_files:
                            for img_path in img_files:
                                all_paths.append(img_path)
                                all_labels.append(category)
                            print(f"  类别 '{category}': {len(img_files)} 张图片")
                        else:
                            print(f"  警告: 类别 '{category}' 下未找到图片")
                    else:
                        print(f"  警告: 类别文件夹 '{category}' 不存在")
                
                if not all_paths:
                    return "未找到测试数据"
                
                print(f"\n总计: {len(all_paths)} 张测试图片")
                
                # 预测
                predictions = []
                
                print("开始批量预测...")
                for i, img_path in enumerate(all_paths):
                    try:
                        img = preprocess_image(img_path, augment=False)
                        img = tf.expand_dims(img, axis=0)
                        pred_logits = model.predict(img, verbose=0)[0]
                        pred_idx = np.argmax(pred_logits)
                        
                        predictions.append(pred_idx)
                        
                        # 显示进度
                        if (i + 1) % 50 == 0:
                            print(f"  已处理 {i + 1}/{len(all_paths)} 张图片")
                            
                    except Exception as e:
                        print(f"  处理图片失败 {os.path.basename(img_path)}: {str(e)}")
                        predictions.append(-1)  # 标记失败
                
                # 转换标签
                true_indices = [label_to_index[label] for label in all_labels]
                predictions = np.array(predictions)
                true_indices = np.array(true_indices)
                
                # 移除失败的预测
                valid_mask = predictions != -1
                if np.sum(valid_mask) < len(predictions):
                    print(f"\n警告: {len(predictions) - np.sum(valid_mask)} 张图片预测失败")
                    predictions = predictions[valid_mask]
                    true_indices = true_indices[valid_mask]
                    all_paths = np.array(all_paths)[valid_mask].tolist()
                    all_labels = np.array(all_labels)[valid_mask].tolist()
                
                if len(predictions) == 0:
                    return "所有预测都失败了"
                
                # 计算指标
                metrics = calculate_metrics(true_indices, predictions, len(LABEL_NAMES))
                
                # 生成时间戳
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # 保存详细结果
                results = {
                    'test_data_dir': test_dir,
                    'total_images': len(all_paths),
                    'accuracy': float(metrics['accuracy']),
                    'precision_weighted': float(metrics['precision_weighted']),
                    'recall_weighted': float(metrics['recall_weighted']),
                    'f1_weighted': float(metrics['f1_weighted']),
                    'precision_per_class': metrics['precision_per_class'].tolist(),
                    'recall_per_class': metrics['recall_per_class'].tolist(),
                    'f1_per_class': metrics['f1_per_class'].tolist(),
                    'support_per_class': metrics['support_per_class'].tolist(),
                    'predictions': predictions.tolist(),
                    'true_labels': true_indices.tolist(),
                    'image_paths': all_paths,
                    'category_labels': all_labels,
                    'label_mapping': index_to_label,
                    'evaluation_time': timestamp
                }
                
                # 保存到文件
                results_file = f"quick_evaluation_{timestamp}.json"
                with open(results_file, "w", encoding='utf-8') as f:
                    json.dump(results, f, indent=4, ensure_ascii=False)
                
                return {
                    'metrics': metrics,
                    'total_samples': len(all_paths),
                    'results_file': results_file,
                    'true_labels': true_indices,
                    'predictions': predictions
                }
            
            # 进行预测
            print("\n" + "="*60)
            print("该模型用于识别晶状体类别")
            print(f"支持的类别：{', '.join(LABEL_NAMES)}")
            print("="*60)
            print("预测模式选择：")
            print("1. 标准预测（默认）")
            print("2. 增强预测")
            print("3. 批量检测指标（精确率、召回率等）")
            print("="*60)
            print("输入图片路径即可预测，输入 'exit/退出/q' 完成并汇总")
            
            total_pred = 0
            correct_pred = 0
            
            # 循环
            while True:
                img_input = input("\n请输入图片路径或选择模式 (3-批量检测): ").strip()
                
                if img_input.lower() in ['exit', '退出', 'q', 'quit']:
                    break
                
                # 批量检测模式
                if img_input == '3':
                    print("\n" + "="*60)
                    print("批量检测模式")
                    print("="*60)
                    
                    # 输入测试数据文件夹路径
                    test_data_dir = input("请输入测试数据文件夹路径（包含类别子文件夹）: ").strip()
                    
                    if not os.path.exists(test_data_dir):
                        print(f"错误：文件夹 '{test_data_dir}' 不存在")
                        continue
                    
                    # 使用快速评估函数
                    results = quick_evaluation(test_data_dir)
                    
                    if isinstance(results, str):
                        print(f"\n错误: {results}")
                        continue
                    
                    metrics = results['metrics']
                    
                    # 显示结果
                    print("\n" + "="*60)
                    print("批量检测结果")
                    print("="*60)
                    print(f"测试图片数量: {results['total_samples']}")
                    print(f"整体准确率: {metrics['accuracy']:.4f}")
                    print(f"加权精确率: {metrics['precision_weighted']:.4f}")
                    print(f"加权召回率: {metrics['recall_weighted']:.4f}")
                    print(f"加权F1-score: {metrics['f1_weighted']:.4f}")
                    
                    print("\n各类别详细指标:")
                    print("-" * 60)
                    print(f"{'类别':<25} {'精确率':<10} {'召回率':<10} {'F1-score':<10} {'样本数':<10}")
                    print("-" * 60)
                    for i, label_name in enumerate(LABEL_NAMES):
                        print(f"{label_name:<25} {metrics['precision_per_class'][i]:<10.4f} "
                              f"{metrics['recall_per_class'][i]:<10.4f} "
                              f"{metrics['f1_per_class'][i]:<10.4f} "
                              f"{metrics['support_per_class'][i]:<10}")
                    
                    print("-" * 60)
                    print(f"{'宏平均':<25} {metrics['precision_macro']:<10.4f} {metrics['recall_macro']:<10.4f} {metrics['f1_macro']:<10.4f}")
                    print(f"{'加权平均':<25} {metrics['precision_weighted']:<10.4f} {metrics['recall_weighted']:<10.4f} {metrics['f1_weighted']:<10.4f}")
                    
                    # 显示混淆矩阵
                    cm = metrics['confusion_matrix']
                    print("\n混淆矩阵:")
                    print("-" * 60)
                    print("实际\\预测", end="")
                    for label_name in LABEL_NAMES:
                        print(f"{label_name[:10]:>12}", end="")
                    print()
                    print("-" * (12 * (len(LABEL_NAMES) + 1)))
                    
                    for i, row in enumerate(cm):
                        print(f"{LABEL_NAMES[i]:<12}", end="")
                        for value in row:
                            print(f"{value:>12}", end="")
                        print()
                    
                    print(f"\n详细结果已保存到: {results['results_file']}")
                    
                    # 询问是否绘制可视化图表
                    draw_plots = input("\n是否绘制可视化图表？(y/n): ").strip().lower()
                    if draw_plots in ['y', 'yes', '是']:
                        try:
                            # 1. 混淆矩阵热力图
                            plt.figure(figsize=(10, 8))
                            # 使用matplotlib绘制热力图
                            plt.imshow(cm, cmap='Blues', interpolation='nearest')
                            plt.colorbar()
                            
                            # 添加数值标签
                            for i in range(len(LABEL_NAMES)):
                                for j in range(len(LABEL_NAMES)):
                                    plt.text(j, i, str(cm[i, j]),
                                            ha="center", va="center",
                                            color="white" if cm[i, j] > cm.max()/2 else "black")
                            
                            plt.xticks(range(len(LABEL_NAMES)), [name[:10] for name in LABEL_NAMES], rotation=45)
                            plt.yticks(range(len(LABEL_NAMES)), LABEL_NAMES)
                            plt.xlabel('Predicted Label')
                            plt.ylabel('True Label')
                            plt.title('confusion_matrix')
                            plt.tight_layout()
                            
                            cm_file = f"confusion_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                            plt.savefig(cm_file, dpi=300, bbox_inches='tight')
                            plt.close()
                            print(f"混淆矩阵已保存为：{cm_file}")
                            
                            # 2. 指标对比柱状图
                            plt.figure(figsize=(12, 6))
                            x = np.arange(len(LABEL_NAMES))
                            width = 0.25
                            
                            plt.bar(x - width, metrics['precision_per_class'], width, label='Precision', color='skyblue')
                            plt.bar(x, metrics['recall_per_class'], width, label='Recall', color='lightgreen')
                            plt.bar(x + width, metrics['f1_per_class'], width, label='F1-score', color='salmon')
                            
                            plt.xlabel('Class')
                            plt.ylabel('Score')
                            plt.title('metrics_comparison')
                            plt.xticks(x, [name[:15] for name in LABEL_NAMES], rotation=45, ha='right')
                            plt.legend()
                            plt.grid(True, alpha=0.3)
                            plt.tight_layout()
                            
                            metrics_file = f"metrics_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                            plt.savefig(metrics_file, dpi=300, bbox_inches='tight')
                            plt.close()
                            print(f"指标对比图已保存为：{metrics_file}")
                            
                            # 3. 准确率饼图
                            correct = np.sum(results['predictions'] == results['true_labels'])
                            incorrect = len(results['predictions']) - correct
                            
                            plt.figure(figsize=(8, 8))
                            sizes = [correct, incorrect]
                            labels = [f' correct({correct})', f' incorrect({incorrect})']
                            colors = ['#4CAF50', '#F44336']
                            
                            plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                   startangle=90, shadow=True)
                            plt.axis('equal')
                            plt.title(f'Acc: {metrics["accuracy"]:.2%}')
                            plt.tight_layout()
                            
                            pie_file = f"accuracy_pie_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                            plt.savefig(pie_file, dpi=300, bbox_inches='tight')
                            plt.close()
                            print(f"准确率饼图已保存为：{pie_file}")
                            
                        except Exception as e:
                            print(f"绘图失败：{str(e)}")
                    
                    continue
                
                try:
                    # 选择预测模式
                    mode = input("选择预测模式 (1-标准, 2-增强, 默认为标准): ").strip()
                    use_tta = mode == '2'
                    
                    if use_tta:
                        print("使用测试时增强进行预测...")
                        pred_logits = predict_with_tta(img_input)
                        pred_probs = tf.nn.softmax(pred_logits).numpy()
                    else:
                        # 标准预测
                        img_tensor = preprocess_image(img_input, augment=False)
                        img_tensor = tf.expand_dims(img_tensor, axis=0)
                        pred_logits = model.predict(img_tensor, verbose=0)[0]
                        pred_probs = tf.nn.softmax(pred_logits).numpy()
                    
                    pred_idx = np.argmax(pred_probs)
                    pred_label = index_to_label[pred_idx]
                    pred_conf = pred_probs[pred_idx]
                    
                    # 显示所有类别的概率
                    print(f"\n预测结果：{pred_label}")
                    print(f"置信度：{pred_conf:.4f}")
                    print("\n所有类别概率：")
                    for i, label in enumerate(LABEL_NAMES):
                        print(f"  {label}: {pred_probs[i]:.4f}")
                    
                    # 手动输入真实标签以统计准确率
                    true_label = input(f"\n请输入真实类别（{', '.join(LABEL_NAMES)}）（回车跳过统计）：").strip()
                    if true_label:
                        total_pred += 1
                        if true_label not in LABEL_NAMES:
                            print(f"标签无效；支持的标签：{', '.join(LABEL_NAMES)}")
                        else:
                            if true_label == pred_label:
                                correct_pred += 1
                                print("预测正确！")
                            else:
                                print(f"预测错误（真实类别：{true_label}）")
                    else:
                        print("未输入真实类别，不计入统计")
                
                except FileNotFoundError as e:
                    print(f"\n错误：{e}")
                    print("提示：请检查图片路径是否正确，文件名/后缀是否有误")
                except Exception as e:
                    print(f"\n预测失败：{str(e)}")
                    print("提示：请确保图片格式为jpg/jpeg/png，且文件未损坏")
            
            # 统计预测结果 
            print("\n" + "="*60)
            print("预测的统计结果：")
            print("="*60)
            if total_pred == 0:
                print("未进行有效预测统计")
            else:
                accuracy = (correct_pred / total_pred) * 100
                print(f"总预测次数：{total_pred}")
                print(f"正确预测次数：{correct_pred}")
                print(f"预测准确率：{accuracy:.2f}%")
            
            input("\n程序执行完毕，按回车键退出...")
        
        # 模型不存在时，检查数据并训练
        else:
            print(f"\n未检测到模型文件：{MODEL_SAVE_PATH}")
            print("尝试加载数据进行模型训练...")
            
            if not os.path.exists("data"):
                print("\n" + "="*60)
                print("错误：未检测到数据文件夹 'data'")
                print("="*60)
                print("需要按以下要求操作后重新运行程序：")
                print("1. 在当前目录创建名为 'data' 的文件夹")
                print("2. 按类别存放图片文件（jpg/jpeg/png）：")
                print("3.若存在模型，可跳过1、2；请确保模型名称为predictive_model.h5并与该程序位于同一目录")
                print("   - data/normal/ ")
                print("   - data/cataract/ ")
                print("   - data/glaucoma/ ")
                print("   - data/diabetic_retinopathy/ ")
                print("="*60)
                input("\n按回车键退出...")
                exit()
            
            # 检查图片是否存在
            img_paths = glob.glob('data/*/*.jpg') + glob.glob('data/*/*.jpeg') + glob.glob('data/*/*.png')
            if len(img_paths) == 0:
                print("\n" + "="*60)
                print("错误：data文件夹下未找到任何图片文件")
                print("需要按以下要求操作后重新运行程序：")
                print("1. 在当前目录创建名为 'data' 的文件夹")
                print("2. 按类别存放图片文件（jpg/jpeg/png）：")
                print("3.若存在模型，可跳过1、2，请确保模型名称为predictive_model.h5并与该程序位于同一目录")
                print("   - data/normal/ ")
                print("   - data/cataract/ ")
                print("   - data/glaucoma/ ")
                print("   - data/diabetic_retinopathy/ ")
                print("请确保图片格式为jpg/jpeg/png，且存放在对应类别子文件夹中")
                print("="*60)
                input("\n按回车键退出...")
                exit()
            
            # 数据预处理
            print(f"检测到有效图片数量：{len(img_paths)}")

            all_labels = [path.split(os.sep)[1] for path in img_paths]
            unique_labels = np.unique(all_labels)
            print(f"检测到类别：{', '.join(unique_labels)}")
            
            label2idx = {name: i for i, name in enumerate(unique_labels)}
            idx2label = {i: name for i, name in enumerate(unique_labels)}
            label_ids = [label2idx[label] for label in all_labels]
            np.random.seed(1) 
            shuffle_idx = np.random.permutation(len(img_paths))  # 打乱数据
            img_paths = np.array(img_paths)[shuffle_idx]
            label_ids = np.array(label_ids)[shuffle_idx]   
            # 60%训练，20%验证，20%测试
            train_idx = int(len(img_paths) * 0.6)
            val_idx = int(len(img_paths) * 0.8)
            
            train_paths, train_labels = img_paths[:train_idx], label_ids[:train_idx]
            val_paths, val_labels = img_paths[train_idx:val_idx], label_ids[train_idx:val_idx]
            test_paths, test_labels = img_paths[val_idx:], label_ids[val_idx:]
            
            print(f"训练集：{len(train_paths)} 张，验证集：{len(val_paths)} 张，测试集：{len(test_paths)} 张")
            
            # 数据增强函数
            def augment_image(image, label):
                # 随机水平翻转
                image = tf.cond(
                    tf.random.uniform(()) > 0.5,
                    lambda: tf.image.flip_left_right(image),
                    lambda: image
                )
                
                # 随机旋转
                k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
                image = tf.image.rot90(image, k=k)
                
                # 随机亮度调整
                image = tf.image.random_brightness(image, max_delta=0.05)
                
                # 随机对比度调整
                image = tf.image.random_contrast(image, lower=0.95, upper=1.05)
                
                return image, label
            
            # 加载图片函数
            def load_image(path, label, augment=False):
                image = tf.io.read_file(path)
                image = tf.image.decode_image(image, channels=3, expand_animations=False)
                image = tf.image.resize(image, [128, 128])
                image = tf.cast(image, tf.float32) / 255.0
                
                if augment:
                    image, label = augment_image(image, label)
                
                return image, label
            
            # 构建Dataset
            AUTOTUNE = tf.data.experimental.AUTOTUNE
            
            # 训练集使用数据增强
            train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
            train_ds = train_ds.map(lambda x, y: load_image(x, y, augment=True), num_parallel_calls=AUTOTUNE)
            
            # 验证集和测试集不使用数据增强
            val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
            val_ds = val_ds.map(lambda x, y: load_image(x, y, augment=False), num_parallel_calls=AUTOTUNE)
            
            test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))
            test_ds = test_ds.map(lambda x, y: load_image(x, y, augment=False), num_parallel_calls=AUTOTUNE)
            
            BATCH_SIZE = 32
            train_ds = train_ds.repeat().shuffle(640).batch(BATCH_SIZE).prefetch(AUTOTUNE)
            val_ds = val_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
            test_ds = test_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
            
            # 构建训练模型
            model = build_model(num_classes=len(unique_labels), training_mode=True)
            print("\n模型结构：")
            print(model.summary())
            
            # 添加早停和学习率衰减回调
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            )
            
            reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=6,
                min_lr=1e-6,
                verbose=1
            )
            
            train_steps = len(train_paths) // BATCH_SIZE
            val_steps = len(val_paths) // BATCH_SIZE
            
            print(f"\n开始训练")
            history = model.fit(
                train_ds,
                epochs=50, 
                steps_per_epoch=train_steps,
                validation_data=val_ds,
                validation_steps=val_steps,
                callbacks=[checkpoint_callback, early_stopping, reduce_lr]
            )
            
            # 在测试集上评估
            print("\n在测试集上评估模型...")
            test_loss, test_acc = model.evaluate(test_ds, verbose=1)
            print(f"测试集准确率: {test_acc:.4f}")
            print("\n" + "="*60)
            print("测试集详细评估结果")
            print("="*60)
            
            # 获取测试集所有预测结果
            test_predictions = []
            test_true_labels = []
            
            for images, labels in test_ds.unbatch().batch(32):
                preds = model.predict(images, verbose=0)
                pred_classes = np.argmax(preds, axis=1)
                test_predictions.extend(pred_classes)
                test_true_labels.extend(labels.numpy())
            
            test_predictions = np.array(test_predictions)
            test_true_labels = np.array(test_true_labels)
            
            # 计算准确率
            test_accuracy = np.mean(test_predictions == test_true_labels)
            print(f"测试集准确率: {test_accuracy:.4f}")
            
            # 计算精确率、召回率、F1-score（使用自定义函数）
            metrics = calculate_metrics(test_true_labels, test_predictions, len(unique_labels))
            
            print("\n各类别详细指标:")
            print("-" * 60)
            print(f"{'类别':<25} {'精确率':<10} {'召回率':<10} {'F1-score':<10} {'样本数':<10}")
            print("-" * 60)
            for i, label_name in enumerate(unique_labels):
                print(f"{label_name:<25} {metrics['precision_per_class'][i]:<10.4f} "
                      f"{metrics['recall_per_class'][i]:<10.4f} "
                      f"{metrics['f1_per_class'][i]:<10.4f} "
                      f"{metrics['support_per_class'][i]:<10}")
            
            print("-" * 60)
            print(f"{'宏平均':<25} {metrics['precision_macro']:<10.4f} {metrics['recall_macro']:<10.4f} {metrics['f1_macro']:<10.4f}")
            print(f"{'加权平均':<25} {metrics['precision_weighted']:<10.4f} {metrics['recall_weighted']:<10.4f} {metrics['f1_weighted']:<10.4f}")
            
            # 显示混淆矩阵
            cm = metrics['confusion_matrix']
            print("\n混淆矩阵:")
            print("-" * 60)
            # 获取类别名称（按索引顺序）
            target_names = [idx2label[i] for i in range(len(unique_labels))]
            print("实际\\预测", end="")
            for label_name in target_names:
                print(f"{label_name[:10]:>12}", end="")
            print()
            print("-" * (12 * (len(target_names) + 1)))
            
            # 打印混淆矩阵内容
            for i, row in enumerate(cm):
                print(f"{target_names[i]:<12}", end="")
                for value in row:
                    print(f"{value:>12}", end="")
                print()
            
            # 保存详细评估结果
            evaluation_results = {
                'test_accuracy': float(test_accuracy),
                'metrics': {
                    'accuracy': float(metrics['accuracy']),
                    'precision_per_class': metrics['precision_per_class'].tolist(),
                    'recall_per_class': metrics['recall_per_class'].tolist(),
                    'f1_per_class': metrics['f1_per_class'].tolist(),
                    'support_per_class': metrics['support_per_class'].tolist(),
                    'precision_macro': float(metrics['precision_macro']),
                    'recall_macro': float(metrics['recall_macro']),
                    'f1_macro': float(metrics['f1_macro']),
                    'precision_weighted': float(metrics['precision_weighted']),
                    'recall_weighted': float(metrics['recall_weighted']),
                    'f1_weighted': float(metrics['f1_weighted'])
                },
                'confusion_matrix': cm.tolist(),
                'predictions': test_predictions.tolist(),
                'true_labels': test_true_labels.tolist(),
                'label_mapping': idx2label,
                'test_set_size': len(test_paths)
            }
            
            with open("detailed_evaluation_results.json", "w", encoding='utf-8') as f:
                json.dump(evaluation_results, f, indent=4, ensure_ascii=False)
            print("\n详细评估结果已保存到：detailed_evaluation_results.json")
            
            # 显示各类别准确率
            print("\n各类别准确率:")
            for i, label_name in enumerate(unique_labels):
                mask = test_true_labels == i
                if np.sum(mask) > 0:
                    class_acc = np.mean(test_predictions[mask] == test_true_labels[mask])
                    print(f"  {label_name}: {class_acc:.4f} ({np.sum(mask)}张图片)")
            
            # 保存测试结果
            test_results = {
                'test_accuracy': float(test_accuracy),
                'test_predictions': test_predictions.tolist(),
                'test_true_labels': test_true_labels.tolist(),
                'label_mapping': idx2label
            }
            
            with open("test_results.json", "w") as f:
                json.dump(test_results, f, indent=4)
            print("\n测试结果已保存到：test_results.json")
            
            # 随机展示测试集预测结果
            print("\n随机展示测试集预测结果:")
            print("-" * 60)
            
            # 选择要展示的数量
            num_samples_to_show = input("\n要展示多少个测试样本的预测结果？(默认10个): ").strip()
            try:
                num_samples_to_show = int(num_samples_to_show) if num_samples_to_show else 10
            except ValueError:
                num_samples_to_show = 10
                print(f"输入无效，使用默认值{num_samples_to_show}")
            
            # 确保不超过测试集大小
            num_samples_to_show = min(num_samples_to_show, len(test_paths))
            print(f"将展示 {num_samples_to_show} 个测试样本的预测结果")
            
            # 随机选择指定数量的测试样本
            random_indices = np.random.choice(len(test_paths), num_samples_to_show, replace=False)
            
            correct_count = 0
            for count, idx in enumerate(random_indices, 1):
                img_path = test_paths[idx]
                true_label_idx = test_labels[idx]
                true_label_name = idx2label[true_label_idx]
                
                # 预测
                img_tensor, _ = load_image(img_path, 0, augment=False)
                img_tensor = tf.expand_dims(img_tensor, axis=0)
                pred_logits = model.predict(img_tensor, verbose=0)[0]
                pred_probs = tf.nn.softmax(pred_logits).numpy()
                pred_idx = np.argmax(pred_probs)
                pred_label_name = idx2label[pred_idx]
                pred_conf = pred_probs[pred_idx]
                
                is_correct = pred_idx == true_label_idx
                if is_correct:
                    correct_count += 1
                status = "✓ 正确" if is_correct else "✗ 错误"
                
                print(f"\n样本 {count}/{num_samples_to_show}")
                print(f"图片: {os.path.basename(img_path)}")
                print(f"真实类别: {true_label_name}")
                print(f"预测类别: {pred_label_name} (置信度: {pred_conf:.4f})")
                print(f"结果: {status}")
                print(f"所有类别概率:")
                for i, label in enumerate(unique_labels):
                    print(f"  {label}: {pred_probs[i]:<6.4f}")
            
            print("-" * 60)
            print(f"展示的 {num_samples_to_show} 个样本中，正确预测: {correct_count} 个，准确率: {correct_count/num_samples_to_show*100:.1f}%")
            
            # 保存训练历史
            with open("train_history.json", "w") as f:
                json.dump(history.history, f, indent=4)
            print("训练日志已保存：train_history.json")
            
            # 绘制训练曲线
            plt.figure(figsize=(12, 4))
            
            actual_epochs = len(history.history['acc'])
            
            plt.subplot(1, 2, 1)
            plt.plot(range(1, actual_epochs + 1), history.history['acc'], label='acc')
            plt.plot(range(1, actual_epochs + 1), history.history['val_acc'], label='val_acc')
            plt.title('acc')
            plt.xlabel('Epoch')
            plt.ylabel('acc')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 2, 2)
            plt.plot(range(1, actual_epochs + 1), history.history['loss'], label='loss')
            plt.plot(range(1, actual_epochs + 1), history.history['val_loss'], label='val_loss')
            plt.title('loss')
            plt.xlabel('Epoch')
            plt.ylabel('loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            plt.savefig("train_curve.png", dpi=300, bbox_inches='tight')
            plt.close()  # 关闭图形，释放内存
            
            # 检查是否成功保存
            if os.path.exists("train_curve.png"):
                file_size = os.path.getsize("train_curve.png")
                print(f"训练曲线已成功保存为 train_curve.png (文件大小: {file_size} 字节)")
            else:
                print("警告: 训练曲线文件可能未成功创建")
            
            print("\n训练完成！")
            print(f"模型已保存为：{MODEL_SAVE_PATH}")
            print(f"最佳验证准确率：{max(history.history['val_acc']):.4f}")
            print(f"测试集准确率：{test_acc:.4f}")
    
    except KeyboardInterrupt:
        print("\n\n程序被用户中断 (Ctrl+C)")
        input("按回车键退出...")
    
    except Exception as e:
        print(f"\n{'='*60}")
        print("程序运行出现错误！")
        print(f"{'='*60}")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {str(e)}")
        
        # 打印详细的错误追踪
        import traceback
        print(f"\n详细的错误追踪:")
        print("-" * 60)
        traceback.print_exc()
        print("-" * 60)
        
        # 保存错误日志
        try:
            error_log = {
                'error_type': type(e).__name__,
                'error_message': str(e),
                'error_traceback': traceback.format_exc()
            }
            
            with open("error_log.json", "w") as f:
                json.dump(error_log, f, indent=4)
            print(f"\n错误日志已保存到: error_log.json")
        except:
            print("\n无法保存错误日志")
        
        input("\n按回车键退出程序...")
input("程序执行完毕，按回车键退出")