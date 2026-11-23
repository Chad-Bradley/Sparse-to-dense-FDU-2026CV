baseline
6个loss
9个数据增强
4个上采样
3个无效点处理
5个network

15个epoch
baseline每个人跑 
loss 张 6 02_augmentation\depth_noise.sh
上采样 刘 4 02_augmentation\lighting nocolor nogeometry
无效点+unet 董 5 02_augmentation\no_normalize.sh  none.sh sparsifier_dynamic.sh
剩下四个网络 孔 5 02_augmentation\sparsifier_grid.sh  translate20.sh