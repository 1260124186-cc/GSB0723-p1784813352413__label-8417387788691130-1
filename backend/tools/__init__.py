# -*- coding: utf-8 -*-
"""
工程化交付工具包 (engineering delivery tools)

该包为仿真框架提供「运行方式区分 / 依赖固定 / 入口收敛 / 失败定位」四类能力，
所有代码均独立于 core/ 与 algorithms/ 下的算法实现，不改变实验行为。

模块:
    reproducibility  统一随机种子、采集运行环境指纹 (env manifest)
    doctor           运行前体检，把失败归类为 环境 / 配置 / 数据 / 运行时
"""
