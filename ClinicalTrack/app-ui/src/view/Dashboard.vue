<script setup>
import { ref } from 'vue'

// 模拟数据
const tableData = ref([
  { date: '2023-10-01', name: '项目A', status: '进行中' },
  { date: '2023-10-02', name: '项目B', status: '已完成' },
])
</script>

<template>
<!-- 统计卡片 -->
    <el-row :gutter="20" style="margin-bottom: 20px;">
      <el-col :span="6">
        <el-card shadow="hover">
          <h3>总访问量</h3>
          <h2 style="color: #409EFF">88,460</h2>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover">
          <h3>销售额</h3>
          <h2 style="color: #67C23A">¥ 12,000</h2>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover">
          <h3>订单数</h3>
          <h2 style="color: #E6A23C">560</h2>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover">
          <h3>新增用户</h3>
          <h2 style="color: #F56C6C">123</h2>
        </el-card>
      </el-col>
    </el-row>

    <!-- 数据表格 -->
    <el-card>
      <template #header>
        <div style="display: flex; justify-content: space-between;">
          <span>项目进度表</span>
          <el-button type="primary" link>查看全部</el-button>
        </div>
      </template>
      <el-table :data="tableData" style="width: 100%">
        <el-table-column prop="date" label="日期" />
        <el-table-column prop="name" label="项目名称" />
        <el-table-column prop="status" label="状态">
          <template #default="scope">
            <el-tag :type="scope.row.status === '已完成' ? 'success' : 'primary'">
              {{ scope.row.status }}
            </el-tag>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
</template>

<style scoped>

</style>
