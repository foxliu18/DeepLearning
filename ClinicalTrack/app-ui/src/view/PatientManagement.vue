<script setup lang="ts">
import { ref, computed } from 'vue';
import {
  Search, Plus, Download, Phone, Edit,
  Calendar, Check, AlertTriangle
} from '@element-plus/icons-vue';

// --- 类型定义 ---
interface FollowUp {
  id: string;
  index: number;
  targetDate: string;
  windowPeriod: string;
  actualDate?: string;
  status: 'COMPLETED' | 'MISSED' | 'PENDING';
}

interface Patient {
  id: string;
  displayId: string;
  name: string;
  phone: string;
  doctor: string;
  firstVisitDate: string;
  followUps: FollowUp[];
}

// --- 模拟数据 ---
const patients = ref<Patient[]>([
  {
    id: '1',
    displayId: 'p-1',
    name: '患者 1001',
    phone: '13800100001',
    doctor: 'Dr. Sarah Chen',
    firstVisitDate: '2022-01-04',
    followUps: [
      { id: 'f1', index: 1, targetDate: '2022-07-04', windowPeriod: '2022-06-04 至 2022-08-04', status: 'MISSED' },
      { id: 'f2', index: 2, targetDate: '2023-01-04', windowPeriod: '2022-12-04 至 2023-02-04', actualDate: '2023-01-04', status: 'COMPLETED' },
      { id: 'f3', index: 3, targetDate: '2023-07-04', windowPeriod: '2023-06-04 至 2023-08-04', status: 'COMPLETED' },
    ]
  },
  {
    id: '2',
    displayId: 'p-2',
    name: '患者 1002',
    phone: '13800100002',
    doctor: 'Dr. Emily Watson',
    firstVisitDate: '2022-03-15',
    followUps: [
      { id: 'f4', index: 1, targetDate: '2022-09-15', windowPeriod: '2022-08-15 至 2022-10-15', status: 'COMPLETED' }
    ]
  },
  { id: '3', displayId: 'p-3', name: '患者 1003', phone: '13800100003', doctor: 'Dr. Michael Ross', firstVisitDate: '2022-05-10', followUps: [] },
  { id: '4', displayId: 'p-4', name: '患者 1004', phone: '13800100004', doctor: 'Dr. Emily Watson', firstVisitDate: '2022-06-12', followUps: [] },
]);

const searchQuery = ref('');
const statusFilter = ref('all');
const selectedPatient = ref<Patient>(patients.value[0]);

// --- 过滤逻辑 ---
const filteredPatients = computed(() => {
  return patients.value.filter(p =>
    p.name.includes(searchQuery.value) || p.phone.includes(searchQuery.value)
  );
});

// 处理表格点击
const handleRowClick = (row: Patient) => {
  selectedPatient.value = row;
};

// 状态样式映射
const getStatusTag = (status: string) => {
  if (status === 'COMPLETED') return { type: 'success', label: '已完成', color: '#67C23A' };
  if (status === 'MISSED') return { type: 'danger', label: '未访视', color: '#F56C6C' };
  return { type: 'info', label: '待处理', color: '#909399' };
};
</script>

<template>
  <div class="common-layout bg-[#F2F5F8] min-h-screen p-5">
    <!-- Header 工具栏 -->
    <el-row class="flex items-center justify-between mb-10 bg-white p-4 rounded-xl shadow-sm border border-slate-100">
      <!-- 左侧控件组：搜索 + 过滤器 -->

        <el-input
          v-model="searchQuery"
          placeholder="搜索姓名、ID或电话..."
          :prefix-icon="Search"
          class="w-[320px]"
          clearable
        />


          <span class="text-sm text-slate-500 whitespace-nowrap">状态:</span>
          <el-select v-model="statusFilter" placeholder="全部状态" style="width: 130px">
            <el-option label="全部状态" value="all"/>
            <el-option label="进行中" value="active"/>
            <el-option label="已结束" value="done"/>
          </el-select>



      <!-- 右侧控件组：操作按钮 -->

        <el-button :icon="Download">导出数据</el-button>
        <el-button type="primary" :icon="Plus" class="bg-[#0085d0]">添加患者</el-button>

    </el-row>

    <div class="flex items-center justify-between mb-5 bg-white p-3 rounded-lg shadow-sm">
      <el-row :gutter="20">
      <!-- 左侧列表 -->
      <el-col :span="11">
        <el-card shadow="never" class="list-card" :body-style="{ padding: '0px' }">
          <el-table
            :data="filteredPatients"
            style="width: 100%"
            height="calc(100vh - 180px)"
            highlight-current-row
            @row-click="handleRowClick"
          >
            <el-table-column label="患者信息" min-width="180">
              <template #default="{ row }">
                <div class="py-1">
                  <div class="font-bold text-slate-800">{{ row.name }}</div>
                  <div class="text-xs text-slate-400">{{ row.displayId }} • {{ row.phone }}</div>
                </div>
              </template>
            </el-table-column>
            <el-table-column prop="doctor" label="负责医生" width="150" />
            <el-table-column label="下次随访" width="100">
              <template #default>
                <span class="text-slate-400 text-sm">已结束</span>
              </template>
            </el-table-column>
            <el-table-column width="40" align="right">
              <template #default>
                <el-icon class="text-slate-300"><ArrowRight /></el-icon>
              </template>
            </el-table-column>
          </el-table>
          <div class="p-3 text-center border-t border-slate-100 text-xs text-slate-400 bg-white">
            显示 {{ filteredPatients.length }} 位患者
          </div>
        </el-card>
      </el-col>

      <!-- 右侧详情 -->
      <el-col :span="13">
        <el-card shadow="never" class="detail-card" v-if="selectedPatient">
          <!-- 详情页头部 -->
          <div class="flex justify-between items-start mb-6">
            <div>
              <h2 class="text-2xl font-bold text-slate-800">{{ selectedPatient.name }}</h2>
              <div class="flex items-center gap-2 mt-2">
                <el-tag size="small" effect="plain" type="info">{{ selectedPatient.displayId }}</el-tag>
                <span class="text-sm text-slate-400 tracking-wide">首诊日期: {{ selectedPatient.firstVisitDate }}</span>
              </div>
            </div>
            <div class="flex gap-2">
              <el-button :icon="Phone" round>联系患者</el-button>
              <el-button :icon="Edit" round>编辑资料</el-button>
            </div>
          </div>

          <el-divider />

          <!-- 时间轴部分 -->
          <div class="timeline-container px-4">
            <h3 class="text-base font-bold text-slate-800 mb-6">随访时间轴</h3>

            <el-timeline>
              <el-timeline-item
                v-for="fu in selectedPatient.followUps"
                :key="fu.id"
                :timestamp="`第 ${fu.index} 次随访`"
                placement="top"
                :color="getStatusTag(fu.status).color"
                size="large"
              >
                <el-card shadow="hover" class="follow-up-item-card">
                  <div class="flex justify-between items-start">
                    <div class="space-y-2">
                      <div class="text-lg font-bold text-slate-700">目标日期: {{ fu.targetDate }}</div>
                      <div class="flex items-center gap-2 text-sm text-slate-500">
                        <el-icon><Calendar /></el-icon>
                        窗口期: {{ fu.windowPeriod }}
                      </div>
                      <div v-if="fu.actualDate" class="flex items-center gap-2 text-sm font-bold text-green-600">
                        <el-icon><Check /></el-icon>
                        实际到访: {{ fu.actualDate }}
                      </div>
                    </div>
                    <el-tag :type="getStatusTag(fu.status).type" effect="light" class="font-bold">
                      {{ getStatusTag(fu.status).label }}
                    </el-tag>
                  </div>
                </el-card>
              </el-timeline-item>

              <!-- 无随访计划时的状态 -->
              <el-timeline-item v-if="selectedPatient.followUps.length === 0" color="#DCDFE6">
                <div class="text-slate-400 italic text-sm py-4">
                  暂无随访记录
                </div>
              </el-timeline-item>
            </el-timeline>
          </div>
        </el-card>

        <!-- 未选择时的空状态 -->
        <el-card v-else shadow="never" class="flex flex-col items-center justify-center min-h-[500px]">
          <el-empty description="请从左侧选择一位患者" />
        </el-card>
      </el-col>
    </el-row>
    </div>
  </div>
</template>

<style scoped>
/* Element Plus 定制化样式 */
.list-card {
  border-radius: 12px;
  overflow: hidden;
  border: 1px solid #E4E7ED;
}

.detail-card {
  border-radius: 12px;
  height: calc(100vh - 120px);
  overflow-y: auto;
  border: 1px solid #E4E7ED;
}

/* 隐藏表格原生的边框，使其看起来更像卡片列表 */
:deep(.el-table) {
  --el-table-border-color: transparent;
}

:deep(.el-table__row) {
  cursor: pointer;
}

/* 选中行样式定制 (深蓝色文字 + 浅蓝色背景) */
:deep(.el-table__body tr.current-row > td.el-table__cell) {
  background-color: #EBF5FF !important;
}

/* 时间轴内部卡片定制 */
.follow-up-item-card {
  border-radius: 12px;
  background-color: #F9FBFC;
  border: 1px solid #EBEEF5;
}

:deep(.el-timeline-item__node--large) {
  width: 14px;
  height: 14px;
}

:deep(.el-timeline-item__timestamp) {
  font-weight: 700;
  color: #909399;
  text-transform: uppercase;
  margin-bottom: 8px;
}

/* 美化滚动条 */
.detail-card::-webkit-scrollbar {
  width: 5px;
}
.detail-card::-webkit-scrollbar-thumb {
  background: #DCDFE6;
  border-radius: 10px;
}
</style>
