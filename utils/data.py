import logging
import os
import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels, write_domain_img_file2txt, split_domain_txt2txt
from utils.datautils.core50data import CORE50


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None

    train_data = None
    train_targets = None
    test_data = None
    test_targets = None

class iGanFake(object):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255)
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = args["class_order"]
        self.class_order = class_order

    def download_data(self):

        train_dataset = []
        test_dataset = []
        for id, name in enumerate(self.args["task_name"]):
            root_ = os.path.join(self.args["data_path"], name, 'train')
            sub_classes = os.listdir(root_) if self.args["multiclass"][id] else ['']
            for cls in sub_classes:
                for imgname in os.listdir(os.path.join(root_, cls, '0_real')):
                    train_dataset.append((os.path.join(root_, cls, '0_real', imgname), 0 + 2 * id))
                for imgname in os.listdir(os.path.join(root_, cls, '1_fake')):
                    train_dataset.append((os.path.join(root_, cls, '1_fake', imgname), 1 + 2 * id))

        for id, name in enumerate(self.args["task_name"]):
            root_ = os.path.join(self.args["data_path"], name, 'val')
            sub_classes = os.listdir(root_) if self.args["multiclass"][id] else ['']
            for cls in sub_classes:
                for imgname in os.listdir(os.path.join(root_, cls, '0_real')):
                    test_dataset.append((os.path.join(root_, cls, '0_real', imgname), 0 + 2 * id))
                for imgname in os.listdir(os.path.join(root_, cls, '1_fake')):
                    test_dataset.append((os.path.join(root_, cls, '1_fake', imgname), 1 + 2 * id))

        self.train_data, self.train_targets = split_images_labels(train_dataset)
        self.test_data, self.test_targets = split_images_labels(test_dataset)

class iCore50(iData):
    use_path = False
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    train_split_ratio = 0.7
    train_session_seq = ['s11', 's4', 's2', 's9', 's1', 's6', 's5', 's8']
    test_session_seq = ['s3', 's7', 's10']
    test_split_file_prefix = 'TEST-set'

    def __init__(self, args, split_train4test=False, split_test4test=False):
        self.args = args
        class_order = np.arange(8 * 50).tolist()
        self.class_order = class_order

        self.split_train4test = split_train4test
        self.split_test4test = split_test4test

    def download_data(self):
        train_session_id = self.args.get('task_name', list(range(8)))

        self.train_session_seq = [self.train_session_seq[i] for i in train_session_id]
        logging.info("Training sequence of domains: {}".format(self.train_session_seq))

        datagen = CORE50(root=self.args["data_path"], scenario="ni", train_seq=train_session_id)

        dataset_list = []
        img_list = []
        label_list = []

        if not self.split_train4test:
            for i, train_batch in enumerate(datagen):
                img_list_, label_list_ = train_batch  # img_list_: RGB image data
                print("Loading {}: {} ".format(self.train_session_seq[i], len(img_list_)))
                label_list_ += i * 50
                img_list_ = img_list_.astype(np.uint8)
                # dataset_list.append([imglist, labellist])
                img_list.append(img_list_)
                label_list.append(label_list_)
            train_x = np.concatenate(img_list)
            train_y = np.concatenate(label_list)
            self.train_data = train_x
            self.train_targets = train_y

            test_x, test_y = datagen.get_test_set()
            test_x = test_x.astype(np.uint8)
            self.test_data = test_x
            self.test_targets = test_y
        else:
            self.write2txt()
            train_idx_lst, test_idx_lst = self.read2array()
            train_img_lst = []
            train_label_arr = np.array([], dtype=np.int32)
            test_img_lst = []
            test_label_arr = np.array([], dtype=np.int32)

            for i, train_batch in enumerate(datagen):
                img_list_, label_list_ = train_batch  # img_list_: RGB image data
                print("Loading {}: {} ".format(self.train_session_seq[i], len(img_list_)))
                label_list_ += i * 50
                img_list_ = img_list_.astype(np.uint8)

                train_img_lst.append(img_list_[train_idx_lst[i]])
                train_label_arr = np.append(train_label_arr, label_list_[train_idx_lst[i]])
                test_img_lst.append(img_list_[test_idx_lst[i]])
                test_label_arr = np.append(test_label_arr, label_list_[test_idx_lst[i]])

            if self.split_test4test:
                img_arr, label_arr = datagen.get_test_set()
                img_arr = img_arr.astype(np.uint8)
                train_img_lst.append(img_arr[train_idx_lst[-1]])
                train_label_arr = np.append(train_label_arr, label_arr[train_idx_lst[-1]])
                test_img_lst.append(img_arr[test_idx_lst[-1]])
                test_label_arr = np.append(test_label_arr, label_arr[test_idx_lst[-1]])

            self.train_data = np.concatenate(train_img_lst)
            self.train_targets = train_label_arr

            self.test_data = np.concatenate(test_img_lst)
            self.test_targets = test_label_arr

    def write2txt(self):
        datagen = CORE50(root=self.args["data_path"], scenario="ni")

        if self.split_test4test and os.path.exists(os.path.join(self.args["data_path"],
                                                                self.test_split_file_prefix + '_test_idx.txt')):
            return

        if not os.path.exists(os.path.join(self.args["data_path"], self.train_session_seq[-1]+'_test_idx.txt')):
            print("Writing train-test split index to txt file ...")

            for idx, train_batch in enumerate(datagen):
                img_list_, label_list_ = train_batch
                label_list_ += idx * 50

                train_idx_ = np.random.choice(len(img_list_), int(len(img_list_) * self.train_split_ratio), replace=False)
                test_idx_ = np.setdiff1d(np.arange(len(img_list_)), train_idx_)
                with open(os.path.join(self.args["data_path"], self.train_session_seq[idx]+'_train_idx.txt'), 'w') as f:
                    for i in train_idx_:
                        f.write(str(i) + '\n')
                with open(os.path.join(self.args["data_path"], self.train_session_seq[idx]+'_test_idx.txt'), 'w') as f:
                    for i in test_idx_:
                        f.write(str(i) + '\n')

        if self.split_test4test:
            test_x, test_y = datagen.get_test_set()
            train_idx_ = np.random.choice(len(test_x), int(len(test_x) * self.train_split_ratio), replace=False)
            test_idx_ = np.setdiff1d(np.arange(len(test_x)), train_idx_)
            with open(os.path.join(self.args["data_path"], self.test_split_file_prefix + '_train_idx.txt'), 'w') as f:
                for i in train_idx_:
                    f.write(str(i) + '\n')
            with open(os.path.join(self.args["data_path"], self.test_split_file_prefix + '_test_idx.txt'), 'w') as f:
                for i in test_idx_:
                    f.write(str(i) + '\n')

    def read2array(self):
        def _read2array(seq, train_idx:list, test_idx:list):
            for idx in seq:
                with open(os.path.join(self.args["data_path"], idx+'_train_idx.txt'), 'r') as f:
                    train_idx.append([np.int32(i) for i in f.readlines()])
                with open(os.path.join(self.args["data_path"], idx+'_test_idx.txt'), 'r') as f:
                    test_idx.append([np.int32(i) for i in f.readlines()])
            return train_idx, test_idx

        train_idx, test_idx = [], []
        train_idx, test_idx = _read2array(self.train_session_seq, train_idx, test_idx)

        if self.split_test4test:
            train_idx, test_idx = _read2array(self.test_session_seq, train_idx, test_idx)

        return train_idx, test_idx

class iDomainNet(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_names = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch", ]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                # 重写 target class := original value + taskid * args["increment"]
                for entry in image_list:
                    img_label = int(entry.split()[1])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(os.path.join(self.image_list_root, item[0]))
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iDFEW(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]

        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["set_1", "set_2", "set_3", "set_4", "set_5"]
            elif self.domain_order == 2:
                self.domain_names= ["set_2", "set_3", "set_4", "set_5","set_1"]
            elif self.domain_order == 3:
                self.domain_names= ["set_3", "set_4", "set_5","set_1", "set_2"]
            elif self.domain_order == 4:
                self.domain_names= ["set_4", "set_5", "set_1", "set_2", "set_3"]
            elif self.domain_order == 5:
                self.domain_names= ["set_5","set_1", "set_2", "set_3", "set_4"]

        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iDFEWL(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]

        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["English", "Chinese", "Japanese", "Korean"]
            elif self.domain_order == 2:
                self.domain_names= ["Chinese", "Japanese", "Korean","English"]
            elif self.domain_order == 3:
                self.domain_names= ["Japanese", "Korean", "English", "Chinese"]
            elif self.domain_order == 4:
                self.domain_names= ["Korean", "English", "Chinese", "Japanese"]
            elif self.domain_order == 5:
                self.domain_names= ["Chinese","Korean", "Japanese", "English"]

        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iMAFWL(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["English", "Chinese", "European", "Japanese", "Korean"]
            elif self.domain_order == 2:
                self.domain_names= ["Chinese", "European", "Japanese", "Korean","English"]
            elif self.domain_order == 3:
                self.domain_names= ["European", "Japanese", "Korean","English", "Chinese"]
            elif self.domain_order == 4:
                self.domain_names= ["Japanese", "Korean", "English", "Chinese", "European"]
            elif self.domain_order == 5:
                self.domain_names= ["Korean","English", "Chinese", "European", "Japanese"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iMAFW(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["set_1", "set_2", "set_3", "set_4", "set_5"]
            elif self.domain_order == 2:
                self.domain_names= ["set_2", "set_3", "set_4", "set_5","set_1"]
            elif self.domain_order == 3:
                self.domain_names= ["set_3", "set_4", "set_5","set_1", "set_2"]
            elif self.domain_order == 4:
                self.domain_names= ["set_4", "set_5", "set_1", "set_2", "set_3"]
            elif self.domain_order == 5:
                self.domain_names= ["set_5","set_1", "set_2", "set_3", "set_4"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iRAER(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Classroom", "Dormitory", "Laboratory"]
            elif self.domain_order == 2:
                self.domain_names= ["Dormitory", "Laboratory","Classroom"]
            elif self.domain_order == 3:
                self.domain_names= ["Laboratory","Classroom", "Dormitory"]
            elif self.domain_order == 4:
                self.domain_names= ["Classroom", "Laboratory", "Dormitory"]
            elif self.domain_order == 5:
                self.domain_names= ["Dormitory", "Classroom", "Laboratory"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                if not os.path.exists(image_list_path):
                    print(f"[警告] 文件不存在: {image_list_path}")
                    continue
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    try:
                        img_label = int(entry.split()[2])
                    except Exception as e:
                        print(f"[警告] 无法解析标签: {entry.strip()} -> {e}")
                        continue
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError(f"class_incremental is False, but img_label {img_label} > cl_n_inc {self.cl_n_inc}")
                    else:
                        # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            # 检查每个 class_idx 是否有数据
            class_counts = {}
            for _, label in imgs:
                class_counts[label] = class_counts.get(label, 0) + 1
            for c in range(max(class_counts.keys()) + 1):
                if c not in class_counts:
                    print(f"[警告] 类别 {c} 在数据中没有样本！")
                else:
                    print(f"[信息] 类别 {c} 样本数量: {class_counts[c]}")

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)


    # def download_data(self):
    #     def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
    #         imgs = []
    #         for taskid, image_list_path in enumerate(image_list_paths):
    #             if taskid >= self.nb_sessions:
    #                 break
    #             with open(image_list_path) as f:
    #                 image_list = f.readlines()
    #             for entry in image_list:
    #                 img_label = int(entry.split()[2])
    #                 if self.class_incremental:
    #                     if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
    #                         continue
    #                 elif img_label > self.cl_n_inc:
    #                     raise ValueError("class_incremental is False, but img_label > cl_n_inc")
    #                 else:  # correct the label for DIL tasks
    #                     img_label = img_label + taskid * self.cl_n_inc
    #                 imgs.append((entry.split()[0], img_label))

    #         img_x, img_y = [], []
    #         for item in imgs:
    #             img_x.append(item[0])
    #             img_y.append(item[1])

    #         return np.array(img_x), np.array(img_y)

    #     self.image_list_root = self.args["data_path"]

    #     image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
    #     self.train_data, self.train_targets = _read_data(image_list_paths)

    #     image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
    #     self.test_data, self.test_targets = _read_data(image_list_paths)

class iLANGUAGE(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Chinese", "English", "Japanese", "Korean"]
            elif self.domain_order == 2:
                self.domain_names= ["English", "Japanese", "Korean","Chinese"]
            elif self.domain_order == 3:
                self.domain_names= [ "Japanese", "Korean","Chinese", "English"]
            elif self.domain_order == 4:
                self.domain_names= ["Korean","Chinese", "English", "Japanese"]
            elif self.domain_order == 5:
                self.domain_names= ["English", "Chinese", "Korean", "Japanese"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "train" + "_" + d + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "test" + "_" + d + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iFERV39KAI(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["History", "Terror", "War", "Crisis"]
            elif self.domain_order == 2:
                self.domain_names= ["Terror", "War", "Crisis","History"]
            elif self.domain_order == 3:
                self.domain_names= [ "War", "Crisis","History", "Terror"]
            elif self.domain_order == 4:
                self.domain_names= ["Crisis", "History", "Terror", "War"]
            elif self.domain_order == 5:
                self.domain_names= ["Terror", "History", "Crisis", "War"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "train" + "_" + d + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "test" + "_" + d + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)


class iFERV39K(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Anomaly_Issues", "Daily_Life", "Strong_Interactive_Shows", "Weak_Interactive_Shows"]
            elif self.domain_order == 2:
                self.domain_names= ["Daily_Life", "Strong_Interactive_Shows", "Weak_Interactive_Shows","Anomaly_Issues"]
            elif self.domain_order == 3:
                self.domain_names= [ "Strong_Interactive_Shows", "Weak_Interactive_Shows","Anomaly_Issues", "Daily_Life"]
            elif self.domain_order == 4:
                self.domain_names= ["Strong_Interactive_Shows", "Weak_Interactive_Shows","Anomaly_Issues", "Daily_Life",]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "train" + "_" + d + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "test" + "_" + d + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iDFEW_FERV39K(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Anomaly_Issues", "Daily_Life", "DFEW", "Strong_Interactive_Shows", "Weak_Interactive_Shows"]
            elif self.domain_order == 2:
                self.domain_names= ["Daily_Life", "DFEW", "Strong_Interactive_Shows", "Weak_Interactive_Shows","Anomaly_Issues"]
            elif self.domain_order == 3:
                self.domain_names= [ "DFEW", "Strong_Interactive_Shows", "Weak_Interactive_Shows","Anomaly_Issues", "Daily_Life"]
            elif self.domain_order == 4:
                self.domain_names= ["Strong_Interactive_Shows", "Weak_Interactive_Shows","Anomaly_Issues", "Daily_Life", "DFEW"]
            elif self.domain_order == 5:
                self.domain_names= ["Weak_Interactive_Shows","Anomaly_Issues", "Daily_Life", "DFEW", "Strong_Interactive_Shows"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "train" + "_" + d + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "test" + "_" + d + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iFERV39KDL(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Argue", "Social", "School", "Medicine", "Conflict", "DailyLife"]
            elif self.domain_order == 2:
                self.domain_names= ["Social", "School", "Medicine", "Conflict", "DailyLife","Argue"]
            elif self.domain_order == 3:
                self.domain_names= ["School", "Medicine", "Conflict", "DailyLife","Argue", "Social"]
            elif self.domain_order == 4:
                self.domain_names= ["Medicine", "Conflict", "DailyLife", "Argue", "Social", "School"]
            elif self.domain_order == 5:
                self.domain_names= ["Conflict", "DailyLife", "Argue", "Social", "School", "Medicine"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "train" + "_" + d + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "test" + "_" + d + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iFERV39KSI(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Business", "Experiment", "OfficialEvent", "Crime", "Interview", "Contest"]
            elif self.domain_order == 2:
                self.domain_names= ["Experiment", "OfficialEvent", "Crime", "Interview", "Contest","Business"]
            elif self.domain_order == 3:
                self.domain_names= ["OfficialEvent", "Crime", "Interview", "Contest","Business", "Experiment"]
            elif self.domain_order == 4:
                self.domain_names= ["Crime", "Interview", "Contest", "Business", "Experiment", "OfficialEvent"]
            elif self.domain_order == 5:
                self.domain_names= ["Interview", "Contest", "Business", "Experiment", "OfficialEvent", "Crime"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "train" + "_" + d + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "test" + "_" + d + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iFERV39KWI(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Action", "ScholarReport", "Speech", "ElegantArt", "Liveshow", "Talkshow"]
            elif self.domain_order == 2:
                self.domain_names= ["ScholarReport", "Speech", "ElegantArt", "Liveshow", "Talkshow","Action"]
            elif self.domain_order == 3:
                self.domain_names= ["Speech", "ElegantArt", "Liveshow", "Talkshow","Action", "ScholarReport"]
            elif self.domain_order == 4:
                self.domain_names= ["ElegantArt", "Liveshow", "Talkshow", "Action", "ScholarReport", "Speech"]
            elif self.domain_order == 5:
                self.domain_names= ["Liveshow", "Talkshow", "Action", "ScholarReport", "Speech", "ElegantArt"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "train" + "_" + d + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        # image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        image_list_paths = [os.path.join(self.image_list_root, "test" + "_" + d + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iDFEWL(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]

        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["English", "Chinese", "Japanese", "Korean"]
            elif self.domain_order == 2:
                self.domain_names= ["Chinese", "Japanese", "Korean","English"]
            elif self.domain_order == 3:
                self.domain_names= ["Japanese", "Korean", "English", "Chinese"]
            elif self.domain_order == 4:
                self.domain_names= ["Korean", "English", "Chinese", "Japanese"]
            elif self.domain_order == 5:
                self.domain_names= ["Chinese","Korean", "Japanese", "English"]

        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class iMAFWL(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["English", "Chinese", "European", "Japanese", "Korean"]
            elif self.domain_order == 2:
                self.domain_names= ["Chinese", "European", "Japanese", "Korean","English"]
            elif self.domain_order == 3:
                self.domain_names= ["European", "Japanese", "Korean","English", "Chinese"]
            elif self.domain_order == 4:
                self.domain_names= ["Japanese", "Korean", "English", "Chinese", "European"]
            elif self.domain_order == 5:
                self.domain_names= ["Korean","English", "Chinese", "European", "Japanese"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths) -> tuple[np.ndarray, np.ndarray]:
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[2])
                    if self.class_incremental:
                        if img_label < taskid * self.cl_n_inc or img_label >= (taskid + 1) * self.cl_n_inc:
                            continue
                    elif img_label > self.cl_n_inc:
                        raise ValueError("class_incremental is False, but img_label > cl_n_inc")
                    else:  # correct the label for DIL tasks
                        img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(item[0])
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)

class Few_iDFEW(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]

        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["set_1", "set_2", "set_3", "set_4", "set_5"]
            elif self.domain_order == 2:
                self.domain_names= ["set_2", "set_3", "set_4", "set_5","set_1"]
            elif self.domain_order == 3:
                self.domain_names= ["set_3", "set_4", "set_5","set_1", "set_2"]
            elif self.domain_order == 4:
                self.domain_names= ["set_4", "set_5", "set_1", "set_2", "set_3"]
            elif self.domain_order == 5:
                self.domain_names= ["set_5","set_1", "set_2", "set_3", "set_4"]

        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self, base_shots=None, incr_shots=5, seed=0):
        np.random.seed(seed)
        self.image_list_root = self.args["data_path"]

        # ---------- 1) 读取原始数据 ----------
        def _read_data_raw(paths):
            imgs = []
            for taskid, path in enumerate(paths):
                if taskid >= self.nb_sessions:
                    break
                with open(path) as f:
                    lines = f.readlines()
                for entry in lines:
                    img = entry.split()[0]
                    label = int(entry.split()[2])
                    imgs.append((img, label, taskid))
            xs = np.array([i[0] for i in imgs])
            ys = np.array([i[1] for i in imgs])
            ts = np.array([i[2] for i in imgs])
            return xs, ys, ts

        # ---------- 2) Few-shot 采样 ----------
        def _few_shot_per_session(xs, ys, ts, session_id, shot):
            idx = np.where(ts == session_id)[0]
            xs_sess, ys_sess = xs[idx], ys[idx]
            if shot is None:
                return xs_sess, ys_sess
            final_x, final_y = [], []
            for c in np.unique(ys_sess):
                cls_idx = np.where(ys_sess == c)[0]
                if len(cls_idx) <= shot:
                    chosen = cls_idx
                else:
                    chosen = np.random.choice(cls_idx, shot, replace=False)
                final_x.append(xs_sess[chosen])
                final_y.append(ys_sess[chosen])
            return np.concatenate(final_x), np.concatenate(final_y)

        # ---------- 3) 标签映射 ----------
        def _map_label(raw_labels, session_id):
            mapped = raw_labels.copy()
            if self.class_incremental:  # CIL
                mapped = mapped - session_id * self.cl_n_inc
            else:  # DIL
                mapped = mapped + session_id * self.cl_n_inc
            return mapped

        # ---------- 4) 构建路径 ----------
        train_paths = [os.path.join(self.image_list_root, f"{d}_train.txt") for d in self.domain_names]
        test_paths  = [os.path.join(self.image_list_root, f"{d}_test.txt") for d in self.domain_names]

        raw_train_x, raw_train_y, raw_train_t = _read_data_raw(train_paths)
        raw_test_x, raw_test_y, raw_test_t = _read_data_raw(test_paths)

        # ---------- 5) 处理训练集 few-shot + label 映射 ----------
        final_train_x, final_train_y = [], []
        for s in range(self.nb_sessions):
            if s == 0:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, base_shots)
            else:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, incr_shots)
            y_s_mapped = _map_label(y_s, s)
            final_train_x.append(x_s)
            final_train_y.append(y_s_mapped)
        self.train_data = np.concatenate(final_train_x)
        self.train_targets = np.concatenate(final_train_y)

        # ---------- 6) 处理测试集 ----------
        final_test_x, final_test_y = [], []
        for s in range(self.nb_sessions):
            idx = np.where(raw_test_t == s)[0]
            x_s, y_s = raw_test_x[idx], raw_test_y[idx]
            y_s_mapped = _map_label(y_s, s)
            final_test_x.append(x_s)
            final_test_y.append(y_s_mapped)
        self.test_data = np.concatenate(final_test_x)
        self.test_targets = np.concatenate(final_test_y)

        print(f"[Few-shot] base_shots={base_shots}, incr_shots={incr_shots}")

class Few_iMAFW(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["set_1", "set_2", "set_3", "set_4", "set_5"]
            elif self.domain_order == 2:
                self.domain_names= ["set_2", "set_3", "set_4", "set_5","set_1"]
            elif self.domain_order == 3:
                self.domain_names= ["set_3", "set_4", "set_5","set_1", "set_2"]
            elif self.domain_order == 4:
                self.domain_names= ["set_4", "set_5", "set_1", "set_2", "set_3"]
            elif self.domain_order == 5:
                self.domain_names= ["set_5","set_1", "set_2", "set_3", "set_4"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self, base_shots=None, incr_shots=5, seed=0):
        np.random.seed(seed)
        self.image_list_root = self.args["data_path"]

        # ---------- 1) 读取原始数据 ----------
        def _read_data_raw(paths):
            imgs = []
            for taskid, path in enumerate(paths):
                if taskid >= self.nb_sessions:
                    break
                with open(path) as f:
                    lines = f.readlines()
                for entry in lines:
                    img = entry.split()[0]
                    label = int(entry.split()[2])
                    imgs.append((img, label, taskid))
            xs = np.array([i[0] for i in imgs])
            ys = np.array([i[1] for i in imgs])
            ts = np.array([i[2] for i in imgs])
            return xs, ys, ts

        # ---------- 2) Few-shot 采样 ----------
        def _few_shot_per_session(xs, ys, ts, session_id, shot):
            idx = np.where(ts == session_id)[0]
            xs_sess, ys_sess = xs[idx], ys[idx]
            if shot is None:
                return xs_sess, ys_sess
            final_x, final_y = [], []
            for c in np.unique(ys_sess):
                cls_idx = np.where(ys_sess == c)[0]
                if len(cls_idx) <= shot:
                    chosen = cls_idx
                else:
                    chosen = np.random.choice(cls_idx, shot, replace=False)
                final_x.append(xs_sess[chosen])
                final_y.append(ys_sess[chosen])
            return np.concatenate(final_x), np.concatenate(final_y)

        # ---------- 3) 标签映射 ----------
        def _map_label(raw_labels, session_id):
            mapped = raw_labels.copy()
            if self.class_incremental:  # CIL
                mapped = mapped - session_id * self.cl_n_inc
            else:  # DIL
                mapped = mapped + session_id * self.cl_n_inc
            return mapped

        # ---------- 4) 构建路径 ----------
        train_paths = [os.path.join(self.image_list_root, f"{d}_train.txt") for d in self.domain_names]
        test_paths  = [os.path.join(self.image_list_root, f"{d}_test.txt") for d in self.domain_names]

        raw_train_x, raw_train_y, raw_train_t = _read_data_raw(train_paths)
        raw_test_x, raw_test_y, raw_test_t = _read_data_raw(test_paths)

        # ---------- 5) 处理训练集 few-shot + label 映射 ----------
        final_train_x, final_train_y = [], []
        for s in range(self.nb_sessions):
            if s == 0:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, base_shots)
            else:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, incr_shots)
            y_s_mapped = _map_label(y_s, s)
            final_train_x.append(x_s)
            final_train_y.append(y_s_mapped)
        self.train_data = np.concatenate(final_train_x)
        self.train_targets = np.concatenate(final_train_y)

        # ---------- 6) 处理测试集 ----------
        final_test_x, final_test_y = [], []
        for s in range(self.nb_sessions):
            idx = np.where(raw_test_t == s)[0]
            x_s, y_s = raw_test_x[idx], raw_test_y[idx]
            y_s_mapped = _map_label(y_s, s)
            final_test_x.append(x_s)
            final_test_y.append(y_s_mapped)
        self.test_data = np.concatenate(final_test_x)
        self.test_targets = np.concatenate(final_test_y)

        print(f"[Few-shot] base_shots={base_shots}, incr_shots={incr_shots}")

class Few_iFERV39KAI(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["History", "Terror", "War", "Crisis"]
            elif self.domain_order == 2:
                self.domain_names= ["Terror", "War", "Crisis","History"]
            elif self.domain_order == 3:
                self.domain_names= [ "War", "Crisis","History", "Terror"]
            elif self.domain_order == 4:
                self.domain_names= ["Crisis", "History", "Terror", "War"]
            elif self.domain_order == 5:
                self.domain_names= ["Terror", "History", "Crisis", "War"]
        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self, base_shots=None, incr_shots=5, seed=0):
        np.random.seed(seed)
        self.image_list_root = self.args["data_path"]

        # ---------- 1) 读取原始数据 ----------
        def _read_data_raw(paths):
            imgs = []
            for taskid, path in enumerate(paths):
                if taskid >= self.nb_sessions:
                    break
                with open(path) as f:
                    lines = f.readlines()
                for entry in lines:
                    img = entry.split()[0]
                    label = int(entry.split()[2])
                    imgs.append((img, label, taskid))
            xs = np.array([i[0] for i in imgs])
            ys = np.array([i[1] for i in imgs])
            ts = np.array([i[2] for i in imgs])
            return xs, ys, ts

        # ---------- 2) Few-shot 采样 ----------
        def _few_shot_per_session(xs, ys, ts, session_id, shot):
            idx = np.where(ts == session_id)[0]
            xs_sess, ys_sess = xs[idx], ys[idx]
            if shot is None:
                return xs_sess, ys_sess
            final_x, final_y = [], []
            for c in np.unique(ys_sess):
                cls_idx = np.where(ys_sess == c)[0]
                if len(cls_idx) <= shot:
                    chosen = cls_idx
                else:
                    chosen = np.random.choice(cls_idx, shot, replace=False)
                final_x.append(xs_sess[chosen])
                final_y.append(ys_sess[chosen])
            return np.concatenate(final_x), np.concatenate(final_y)

        # ---------- 3) 标签映射 ----------
        def _map_label(raw_labels, session_id):
            mapped = raw_labels.copy()
            if self.class_incremental:  # CIL
                mapped = mapped - session_id * self.cl_n_inc
            else:  # DIL
                mapped = mapped + session_id * self.cl_n_inc
            return mapped

        # ---------- 4) 构建路径 ----------
        train_paths = [os.path.join(self.image_list_root, f"train_{d}.txt") for d in self.domain_names]
        test_paths  = [os.path.join(self.image_list_root, f"test_{d}.txt") for d in self.domain_names]

        raw_train_x, raw_train_y, raw_train_t = _read_data_raw(train_paths)
        raw_test_x, raw_test_y, raw_test_t = _read_data_raw(test_paths)

        # ---------- 5) 处理训练集 few-shot + label 映射 ----------
        final_train_x, final_train_y = [], []
        for s in range(self.nb_sessions):
            if s == 0:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, base_shots)
            else:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, incr_shots)
            y_s_mapped = _map_label(y_s, s)
            final_train_x.append(x_s)
            final_train_y.append(y_s_mapped)
        self.train_data = np.concatenate(final_train_x)
        self.train_targets = np.concatenate(final_train_y)

        # ---------- 6) 处理测试集 ----------
        final_test_x, final_test_y = [], []
        for s in range(self.nb_sessions):
            idx = np.where(raw_test_t == s)[0]
            x_s, y_s = raw_test_x[idx], raw_test_y[idx]
            y_s_mapped = _map_label(y_s, s)
            final_test_x.append(x_s)
            final_test_y.append(y_s_mapped)
        self.test_data = np.concatenate(final_test_x)
        self.test_targets = np.concatenate(final_test_y)

        print(f"[Few-shot] base_shots={base_shots}, incr_shots={incr_shots}")

class FeW_iFERV39KDL(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Argue", "Social", "School", "Medicine", "Conflict", "DailyLife"]
            elif self.domain_order == 2:
                self.domain_names= ["Social", "School", "Medicine", "Conflict", "DailyLife","Argue"]
            elif self.domain_order == 3:
                self.domain_names= ["School", "Medicine", "Conflict", "DailyLife","Argue", "Social"]
            elif self.domain_order == 4:
                self.domain_names= ["Medicine", "Conflict", "DailyLife", "Argue", "Social", "School"]
            elif self.domain_order == 5:
                self.domain_names= ["Conflict", "DailyLife", "Argue", "Social", "School", "Medicine"]

        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self, base_shots=None, incr_shots=5, seed=0):
        np.random.seed(seed)
        self.image_list_root = self.args["data_path"]

        # ---------- 1) 读取原始数据 ----------
        def _read_data_raw(paths):
            imgs = []
            for taskid, path in enumerate(paths):
                if taskid >= self.nb_sessions:
                    break
                with open(path) as f:
                    lines = f.readlines()
                for entry in lines:
                    img = entry.split()[0]
                    label = int(entry.split()[2])
                    imgs.append((img, label, taskid))
            xs = np.array([i[0] for i in imgs])
            ys = np.array([i[1] for i in imgs])
            ts = np.array([i[2] for i in imgs])
            return xs, ys, ts

        # ---------- 2) Few-shot 采样 ----------
        def _few_shot_per_session(xs, ys, ts, session_id, shot):
            idx = np.where(ts == session_id)[0]
            xs_sess, ys_sess = xs[idx], ys[idx]
            if shot is None:
                return xs_sess, ys_sess
            final_x, final_y = [], []
            for c in np.unique(ys_sess):
                cls_idx = np.where(ys_sess == c)[0]
                if len(cls_idx) <= shot:
                    chosen = cls_idx
                else:
                    chosen = np.random.choice(cls_idx, shot, replace=False)
                final_x.append(xs_sess[chosen])
                final_y.append(ys_sess[chosen])
            return np.concatenate(final_x), np.concatenate(final_y)

        # ---------- 3) 标签映射 ----------
        def _map_label(raw_labels, session_id):
            mapped = raw_labels.copy()
            if self.class_incremental:  # CIL
                mapped = mapped - session_id * self.cl_n_inc
            else:  # DIL
                mapped = mapped + session_id * self.cl_n_inc
            return mapped

        # ---------- 4) 构建路径 ----------
        train_paths = [os.path.join(self.image_list_root, f"train_{d}.txt") for d in self.domain_names]
        test_paths  = [os.path.join(self.image_list_root, f"test_{d}.txt") for d in self.domain_names]

        raw_train_x, raw_train_y, raw_train_t = _read_data_raw(train_paths)
        raw_test_x, raw_test_y, raw_test_t = _read_data_raw(test_paths)

        # ---------- 5) 处理训练集 few-shot + label 映射 ----------
        final_train_x, final_train_y = [], []
        for s in range(self.nb_sessions):
            if s == 0:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, base_shots)
            else:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, incr_shots)
            y_s_mapped = _map_label(y_s, s)
            final_train_x.append(x_s)
            final_train_y.append(y_s_mapped)
        self.train_data = np.concatenate(final_train_x)
        self.train_targets = np.concatenate(final_train_y)

        # ---------- 6) 处理测试集 ----------
        final_test_x, final_test_y = [], []
        for s in range(self.nb_sessions):
            idx = np.where(raw_test_t == s)[0]
            x_s, y_s = raw_test_x[idx], raw_test_y[idx]
            y_s_mapped = _map_label(y_s, s)
            final_test_x.append(x_s)
            final_test_y.append(y_s_mapped)
        self.test_data = np.concatenate(final_test_x)
        self.test_targets = np.concatenate(final_test_y)

        print(f"[Few-shot] base_shots={base_shots}, incr_shots={incr_shots}")

class Few_iFERV39KSI(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Business", "Experiment", "OfficialEvent", "Crime", "Interview", "Contest"]
            elif self.domain_order == 2:
                self.domain_names= ["Experiment", "OfficialEvent", "Crime", "Interview", "Contest","Business"]
            elif self.domain_order == 3:
                self.domain_names= ["OfficialEvent", "Crime", "Interview", "Contest","Business", "Experiment"]
            elif self.domain_order == 4:
                self.domain_names= ["Crime", "Interview", "Contest", "Business", "Experiment", "OfficialEvent"]
            elif self.domain_order == 5:
                self.domain_names= ["Interview", "Contest", "Business", "Experiment", "OfficialEvent", "Crime"]

        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self, base_shots=None, incr_shots=5, seed=0):
        """
        Few-shot 采样在 label 映射前执行。
        base_shots: Base 阶段每类样本数，None = 全部
        incr_shots: 增量阶段每类样本数
        """
        np.random.seed(seed)

        # ===========================================================
        #  1) 读取数据，但不做 label 映射，只保留原始 label
        # ===========================================================
        def _read_data_raw(image_list_paths):
            imgs = []
            for taskid, path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break

                with open(path) as f:
                    lines = f.readlines()

                for entry in lines:
                    img = entry.split()[0]
                    label = int(entry.split()[2])   # 🔥 保留原始 label
                    imgs.append((img, label, taskid))

            xs = np.array([i[0] for i in imgs])
            ys = np.array([i[1] for i in imgs])
            ts = np.array([i[2] for i in imgs])      # 所属 session/domain
            return xs, ys, ts

        # ===========================================================
        #  2) Few-shot：基于原始标签进行分类采样
        # ===========================================================
        def _few_shot_per_session(xs, ys, ts, session_id, shot):
            """
            从属于 session 的原始标签数据中采样 few-shot
            注意：此时 ys 是原始 label，尚未映射！
            """
            # 属于当前 session 的样本
            idx = np.where(ts == session_id)[0]
            xs_sess, ys_sess = xs[idx], ys[idx]

            if shot is None:
                return xs_sess, ys_sess  # base 使用全部数据

            final_x, final_y = [], []
            classes = np.unique(ys_sess)

            for c in classes:
                cls_idx = np.where(ys_sess == c)[0]

                if len(cls_idx) <= shot:
                    chosen = cls_idx
                else:
                    chosen = np.random.choice(cls_idx, shot, replace=False)

                final_x.append(xs_sess[chosen])
                final_y.append(ys_sess[chosen])

            return np.concatenate(final_x), np.concatenate(final_y)

        # ===========================================================
        #  3) 标签映射（CIL / DIL）
        # ===========================================================
        def _map_label(raw_labels, session_id):
            """
            raw_labels: 原始 label
            session_id: 当前 session
            """
            mapped = raw_labels.copy()

            if self.class_incremental:     # CIL
                # 只保留当前 session 的类范围
                mapped = mapped - session_id * self.cl_n_inc
            else:                           # DIL
                # 每个 session 的类空间不同，需要加偏移
                mapped = mapped + session_id * self.cl_n_inc

            return mapped

        # ------------------------- 读取所有 txt ------------------------------
        self.image_list_root = self.args["data_path"]
        train_paths = [
            os.path.join(self.image_list_root, f"train_{d}.txt")
            for d in self.domain_names
        ]
        test_paths = [
            os.path.join(self.image_list_root, f"test_{d}.txt")
            for d in self.domain_names
        ]

        raw_train_x, raw_train_y, raw_train_t = _read_data_raw(train_paths)
        raw_test_x, raw_test_y, raw_test_t = _read_data_raw(test_paths)

        # ===========================================================
        #  4) Few-shot + label mapping per session
        # ===========================================================
        final_train_x, final_train_y = [], []

        for s in range(self.nb_sessions):
            # few-shot BEFORE mapping
            if s == 0:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, base_shots)
            else:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, incr_shots)

            # THEN map labels
            y_s_mapped = _map_label(y_s, s)

            final_train_x.append(x_s)
            final_train_y.append(y_s_mapped)

        self.train_data = np.concatenate(final_train_x)
        self.train_targets = np.concatenate(final_train_y)

        # 测试集不做 few-shot
        final_test_x, final_test_y = [], []
        for s in range(self.nb_sessions):
            idx = np.where(raw_test_t == s)[0]
            x_s, y_s = raw_test_x[idx], raw_test_y[idx]
            y_s_mapped = _map_label(y_s, s)
            final_test_x.append(x_s)
            final_test_y.append(y_s_mapped)

        self.test_data = np.concatenate(final_test_x)
        self.test_targets = np.concatenate(final_test_y)

        print(f"[Few-shot] base_shots={base_shots}, incr_shots={incr_shots}")

class Few_iFERV39KWI(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = (np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist())
        self.class_order = class_order
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_order = args["order"]
            if self.domain_order == 1:
                self.domain_names= ["Action", "ScholarReport", "Speech", "ElegantArt", "Liveshow", "Talkshow"]
            elif self.domain_order == 2:
                self.domain_names= ["ScholarReport", "Speech", "ElegantArt", "Liveshow", "Talkshow","Action"]
            elif self.domain_order == 3:
                self.domain_names= ["Speech", "ElegantArt", "Liveshow", "Talkshow","Action", "ScholarReport"]
            elif self.domain_order == 4:
                self.domain_names= ["ElegantArt", "Liveshow", "Talkshow", "Action", "ScholarReport", "Speech"]
            elif self.domain_order == 5:
                self.domain_names= ["Liveshow", "Talkshow", "Action", "ScholarReport", "Speech", "ElegantArt"]

        self.class_incremental = True if "class_incremental" in args and args["class_incremental"] else False

        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self, base_shots=None, incr_shots=5, seed=0):
        np.random.seed(seed)
        self.image_list_root = self.args["data_path"]

        # ---------- 1) 读取原始数据 ----------
        def _read_data_raw(paths):
            imgs = []
            for taskid, path in enumerate(paths):
                if taskid >= self.nb_sessions:
                    break
                with open(path) as f:
                    lines = f.readlines()
                for entry in lines:
                    img = entry.split()[0]
                    label = int(entry.split()[2])
                    imgs.append((img, label, taskid))
            xs = np.array([i[0] for i in imgs])
            ys = np.array([i[1] for i in imgs])
            ts = np.array([i[2] for i in imgs])
            return xs, ys, ts

        # ---------- 2) Few-shot 采样 ----------
        def _few_shot_per_session(xs, ys, ts, session_id, shot):
            idx = np.where(ts == session_id)[0]
            xs_sess, ys_sess = xs[idx], ys[idx]
            if shot is None:
                return xs_sess, ys_sess
            final_x, final_y = [], []
            for c in np.unique(ys_sess):
                cls_idx = np.where(ys_sess == c)[0]
                if len(cls_idx) <= shot:
                    chosen = cls_idx
                else:
                    chosen = np.random.choice(cls_idx, shot, replace=False)
                final_x.append(xs_sess[chosen])
                final_y.append(ys_sess[chosen])
            return np.concatenate(final_x), np.concatenate(final_y)

        # ---------- 3) 标签映射 ----------
        def _map_label(raw_labels, session_id):
            mapped = raw_labels.copy()
            if self.class_incremental:  # CIL
                mapped = mapped - session_id * self.cl_n_inc
            else:  # DIL
                mapped = mapped + session_id * self.cl_n_inc
            return mapped

        # ---------- 4) 构建路径 ----------
        train_paths = [os.path.join(self.image_list_root, f"train_{d}.txt") for d in self.domain_names]
        test_paths  = [os.path.join(self.image_list_root, f"test_{d}.txt") for d in self.domain_names]

        raw_train_x, raw_train_y, raw_train_t = _read_data_raw(train_paths)
        raw_test_x, raw_test_y, raw_test_t = _read_data_raw(test_paths)

        # ---------- 5) 处理训练集 few-shot + label 映射 ----------
        final_train_x, final_train_y = [], []
        for s in range(self.nb_sessions):
            if s == 0:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, base_shots)
            else:
                x_s, y_s = _few_shot_per_session(raw_train_x, raw_train_y, raw_train_t, s, incr_shots)
            y_s_mapped = _map_label(y_s, s)
            final_train_x.append(x_s)
            final_train_y.append(y_s_mapped)
        self.train_data = np.concatenate(final_train_x)
        self.train_targets = np.concatenate(final_train_y)

        # ---------- 6) 处理测试集 ----------
        final_test_x, final_test_y = [], []
        for s in range(self.nb_sessions):
            idx = np.where(raw_test_t == s)[0]
            x_s, y_s = raw_test_x[idx], raw_test_y[idx]
            y_s_mapped = _map_label(y_s, s)
            final_test_x.append(x_s)
            final_test_y.append(y_s_mapped)
        self.test_data = np.concatenate(final_test_x)
        self.test_targets = np.concatenate(final_test_y)

        print(f"[Few-shot] base_shots={base_shots}, incr_shots={incr_shots}")
