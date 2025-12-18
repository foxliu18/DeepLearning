<script setup lang="ts">
import { ref, reactive, watch } from 'vue';
import { X, Upload, FileText, UserPlus, AlertCircle } from 'lucide-vue-next';
// 模拟类型和外部服务，实际开发中请从相应文件导入
// import { Patient } from '../types';
// import { createPatient } from '../services/dataService';

// --- 模拟外部逻辑 ---
const createPatient = (name: string, phone: string, date: string) => ({
  id: 'P' + Math.random().toString(36).substr(2, 5).toUpperCase(),
  name,
  phone,
  firstVisitDate: date,
  status: 'ACTIVE',
  followUps: []
});

interface Props {
  isOpen: boolean;
}

const props = defineProps<Props>();
const emit = defineEmits(['close', 'import']);

// --- 状态管理 ---
const activeTab = ref<'single' | 'batch'>('single');
const singleData = reactive({
  name: '',
  phone: '',
  date: ''
});
const batchData = ref('');
const error = ref('');

// --- 方法 ---
const resetForm = () => {
  singleData.name = '';
  singleData.phone = '';
  singleData.date = '';
  batchData.value = '';
  error.value = '';
};

const handleClose = () => {
  resetForm();
  emit('close');
};

const handleSingleSubmit = () => {
  if (!singleData.name || !singleData.phone || !singleData.date) {
    error.value = '请填写所有必填项';
    return;
  }
  const newPatient = createPatient(singleData.name, singleData.phone, singleData.date);
  emit('import', [newPatient]);
  handleClose();
};

const handleBatchSubmit = () => {
  if (!batchData.value.trim()) {
    error.value = '请输入CSV数据';
    return;
  }

  try {
    const rows = batchData.value.trim().split('\n');
    const newPatients: any[] = [];

    rows.forEach((row, index) => {
      // 支持中英文逗号
      const parts = row.split(/,|，/);
      if (parts.length < 3) {
          throw new Error(`第 ${index + 1} 行格式错误，需要: 姓名,电话,首次就诊日期`);
      }
      const name = parts[0].trim();
      const phone = parts[1].trim();
      const date = parts[2].trim();

      // 日期校验 YYYY-MM-DD
      if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) {
          throw new Error(`第 ${index + 1} 行日期格式错误 (${date})，请使用 YYYY-MM-DD`);
      }

      newPatients.push(createPatient(name, phone, date));
    });

    emit('import', newPatients);
    handleClose();
  } catch (err: any) {
    error.value = err.message || '解析数据时发生错误';
  }
};

// 切换标签时重置错误信息
watch(activeTab, () => {
  error.value = '';
});
</script>

<template>
  <!-- 使用 Teleport 将模态框挂载到 body，避免 z-index 层级问题 -->
  <Teleport to="body">
    <div v-if="isOpen" class="fixed inset-0 z-50 flex items-center justify-center p-4">
      <!-- 背景遮罩 -->
      <div
        class="absolute inset-0 bg-black/50 backdrop-blur-sm transition-opacity"
        @click="handleClose"
      ></div>

      <!-- 模态框主体 -->
      <div class="relative bg-white rounded-xl shadow-xl w-full max-w-lg overflow-hidden animate-in fade-in zoom-in duration-200">

        <!-- 头部 -->
        <div class="flex items-center justify-between px-6 py-4 border-b border-slate-100">
          <h3 class="text-lg font-bold text-slate-900">导入患者数据</h3>
          <button @click="handleClose" class="text-slate-400 hover:text-slate-600 transition-colors">
            <X :size="20" />
          </button>
        </div>

        <!-- 标签页切换 -->
        <div class="flex border-b border-slate-100">
          <button
            @click="activeTab = 'single'"
            :class="[
              'flex-1 py-3 text-sm font-medium transition-colors',
              activeTab === 'single'
                ? 'text-blue-600 border-b-2 border-blue-600 bg-blue-50'
                : 'text-slate-600 hover:bg-slate-50'
            ]"
          >
            <div class="flex items-center justify-center gap-2">
              <UserPlus :size="16" /> 单条录入
            </div>
          </button>
          <button
            @click="activeTab = 'batch'"
            :class="[
              'flex-1 py-3 text-sm font-medium transition-colors',
              activeTab === 'batch'
                ? 'text-blue-600 border-b-2 border-blue-600 bg-blue-50'
                : 'text-slate-600 hover:bg-slate-50'
            ]"
          >
            <div class="flex items-center justify-center gap-2">
              <FileText :size="16" /> 批量导入 (CSV)
            </div>
          </button>
        </div>

        <!-- 内容区域 -->
        <div class="p-6">
          <!-- 错误提示 -->
          <div
            v-if="error"
            class="mb-4 p-3 bg-red-50 text-red-700 text-sm rounded-lg flex items-start gap-2 animate-in slide-in-from-top-1"
          >
            <AlertCircle :size="16" class="mt-0.5 shrink-0" />
            <span>{{ error }}</span>
          </div>

          <!-- 单条录入表单 -->
          <form
            v-if="activeTab === 'single'"
            @submit.prevent="handleSingleSubmit"
            class="space-y-4"
          >
            <div>
              <label class="block text-sm font-medium text-slate-700 mb-1">姓名</label>
              <input
                v-model="singleData.name"
                type="text"
                class="w-full px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent outline-none transition-all"
                placeholder="例如: 张三"
              />
            </div>
            <div>
              <label class="block text-sm font-medium text-slate-700 mb-1">电话</label>
              <input
                v-model="singleData.phone"
                type="tel"
                class="w-full px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent outline-none transition-all"
                placeholder="例如: 13800138000"
              />
            </div>
            <div>
              <label class="block text-sm font-medium text-slate-700 mb-1">首次就诊日期</label>
              <input
                v-model="singleData.date"
                type="date"
                class="w-full px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent outline-none transition-all"
              />
            </div>
            <div class="pt-2">
              <button
                type="submit"
                class="w-full py-2.5 bg-blue-600 text-white font-medium rounded-lg hover:bg-blue-700 transition-colors shadow-sm active:transform active:scale-[0.98]"
              >
                添加患者
              </button>
            </div>
          </form>

          <!-- 批量导入表单 -->
          <div v-else class="space-y-4">
            <div>
              <label class="block text-sm font-medium text-slate-700 mb-1">粘贴 CSV 数据</label>
              <div class="text-xs text-slate-500 mb-2">格式要求: 姓名,电话,首次就诊日期(YYYY-MM-DD)</div>
              <textarea
                v-model="batchData"
                class="w-full h-32 px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent outline-none font-mono text-sm transition-all"
                placeholder="张三,13800000001,2023-01-15&#10;李四,13900000002,2023-02-20"
              ></textarea>
            </div>
            <div class="pt-2">
              <button
                @click="handleBatchSubmit"
                class="w-full py-2.5 bg-blue-600 text-white font-medium rounded-lg hover:bg-blue-700 transition-colors shadow-sm flex items-center justify-center gap-2 active:transform active:scale-[0.98]"
              >
                <Upload :size="18" /> 批量导入
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
/* 简单的进入动画 */
.animate-in {
  animation: modalIn 0.2s ease-out;
}

@keyframes modalIn {
  from {
    opacity: 0;
    transform: scale(0.95);
  }
  to {
    opacity: 1;
    transform: scale(1);
  }
}

.fade-in {
  animation: fadeIn 0.2s ease-out;
}

@keyframes fadeIn {
  from { opacity: 0; }
  to { opacity: 1; }
}
</style>
