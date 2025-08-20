import os
import random
import shutil


def ensure_dir_exists(dir_name):
    """Makes sure the folder exists on disk.
  Args:
    dir_name: Path string to the folder we want to create.
  """
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)


def moveFile(file_dir, save_dir, rate):
    ensure_dir_exists(save_dir)
    path_dir = os.listdir(file_dir)
    filenumber = len(path_dir)
    picknumber = int(filenumber * rate)
    print(picknumber)
    sample = random.sample(path_dir, picknumber)
    print (sample)
    for name in sample:
        shutil.move(file_dir + name, save_dir + name)


if __name__ == '__main__':
    dataset_path = './dataset/AID_dataset/'
    # 测试集比例
    rate = 0.2
    dataset_name = 'AID'
    ratename = '-' + str(int(10-rate*10)) + str(int(rate*10)) + '/'
    #./dataset/AID_dataset/AID-82/
    new_dataset_path = dataset_path + dataset_name + ratename
    #获取dataset/AID_dataset/AID下30个场景的名称
    dataset_dirs = os.listdir(dataset_path + dataset_name + '/')

    for file in dataset_dirs:
        # file_dir = ./dataset/AID_dataset/AID/（场景）/
        file_dir = dataset_path + dataset_name + '/' + file + '/'

        # train_save_dir = ./dataset/AID_dataset/AID-82/train/（场景）
        train_save_dir = new_dataset_path + '/train/' + file
        val_save_dir = new_dataset_path + '/val/' + file

        val_save_dir = val_save_dir + '/'
        moveFile(file_dir, val_save_dir, rate)

        train_save_dir = train_save_dir + '/'
        moveFile(file_dir, train_save_dir, 1)