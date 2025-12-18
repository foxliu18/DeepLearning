<script setup>
import { ref, reactive, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, Search, Edit, Delete } from '@element-plus/icons-vue'
import { getUserList, addUser, updateUser, deleteUser } from '@/api/user' // 引入接口

// --- 1. 表格数据与查询 ---
const loading = ref(false)
const tableData = ref([])
const total = ref(0)
// 查询参数
const queryParams = reactive({
  pageNum: 1,
  pageSize: 10,
  username: '', // 搜索关键词
})

// 获取数据方法
const loadData = async () => {
  loading.value = true
  try {
    // 调用 API
    const res = await getUserList(queryParams)
    // ⚠️ 注意：根据你 FastAPI 返回的结构调整这里
    // 假设返回结构: { items: [], total: 100 }
    tableData.value = res.items || []
    total.value = res.total || 0
  } catch (error) {
    console.error('获取数据失败', error)
  } finally {
    loading.value = false
  }
}

// 页面加载时请求数据
onMounted(() => {
  loadData()
})

// 搜索
const handleSearch = () => {
  queryParams.pageNum = 1 // 搜索时重置到第一页
  loadData()
}

// --- 2. 弹窗与表单 (添加/修改) ---
const dialogVisible = ref(false)
const dialogTitle = ref('')
const formRef = ref(null)

// 表单数据模型
const formData = reactive({
  id: null,
  username: '',
  email: '',
  role: 'user', // 默认角色
  status: 1, // 1启用 0禁用
})

// 表单验证规则
const rules = {
  username: [{ required: true, message: '请输入用户名', trigger: 'blur' }],
  email: [
    { required: true, message: '请输入邮箱', trigger: 'blur' },
    { type: 'email', message: '邮箱格式不正确', trigger: 'blur' },
  ],
}

// 打开弹窗（新增或编辑）
const openDialog = (row = null) => {
  if (row) {
    dialogTitle.value = '编辑用户'
    // 复制 row 的数据到表单，避免直接引用修改表格数据
    Object.assign(formData, row)
  } else {
    dialogTitle.value = '新增用户'
    // 重置表单
    formData.id = null
    formData.username = ''
    formData.email = ''
    formData.role = 'user'
    formData.status = 1
  }
  dialogVisible.value = true
}

// 提交表单
const handleSubmit = () => {
  formRef.value.validate(async (valid) => {
    if (valid) {
      try {
        if (formData.id) {
          // 有 ID 是修改
          await updateUser(formData.id, formData)
          ElMessage.success('修改成功')
        } else {
          // 无 ID 是新增
          await addUser(formData)
          ElMessage.success('添加成功')
        }
        dialogVisible.value = false
        loadData() // 刷新列表
      } catch (error) {
        // 错误已经在 request.js 拦截处理了，这里可以不做处理
      }
    }
  })
}

// --- 3. 删除逻辑 ---
const handleDelete = (row) => {
  ElMessageBox.confirm(`确定要删除用户 "${row.username}" 吗?`, '警告', {
    confirmButtonText: '确定',
    cancelButtonText: '取消',
    type: 'warning',
  }).then(async () => {
    await deleteUser(row.id)
    ElMessage.success('删除成功')
    loadData() // 刷新列表
  })
}

// --- 4. 分页事件 ---
const handleSizeChange = (val) => {
  queryParams.pageSize = val
  loadData()
}
const handleCurrentChange = (val) => {
  queryParams.pageNum = val
  loadData()
}
</script>

<template>
  <div class="page-container">
    <!-- 1. 顶部搜索栏 -->
    <el-card shadow="never" class="search-card">
      <div class="search-bar">
        <el-input
          v-model="queryParams.username"
          placeholder="搜索用户名..."
          style="width: 200px; margin-right: 10px"
          clearable
          @clear="handleSearch"
          @keyup.enter="handleSearch"
        />
        <el-button type="primary" :icon="Search" @click="handleSearch">查询</el-button>
        <el-button type="success" :icon="Plus" @click="openDialog(null)">新增用户</el-button>
      </div>
    </el-card>

    <!-- 2. 数据表格 -->
    <el-card shadow="never" class="table-card">
      <el-table v-loading="loading" :data="tableData" border style="width: 100%">
        <el-table-column prop="id" label="ID" width="80" />
        <el-table-column prop="username" label="用户名" />
        <el-table-column prop="email" label="邮箱" />
        <el-table-column prop="role" label="角色">
          <template #default="scope">
            <el-tag v-if="scope.row.role === 'admin'" type="danger">管理员</el-tag>
            <el-tag v-else type="info">普通用户</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="status" label="状态">
          <template #default="scope">
            <el-tag :type="scope.row.status === 1 ? 'success' : 'danger'" effect="plain">
              {{ scope.row.status === 1 ? '启用' : '禁用' }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="操作" width="180" fixed="right">
          <template #default="scope">
            <el-button type="primary" link :icon="Edit" @click="openDialog(scope.row)"
              >编辑</el-button
            >
            <el-button type="danger" link :icon="Delete" @click="handleDelete(scope.row)"
              >删除</el-button
            >
          </template>
        </el-table-column>
      </el-table>

      <!-- 3. 分页组件 -->
      <div class="pagination-container">
        <el-pagination
          v-model:current-page="queryParams.pageNum"
          v-model:page-size="queryParams.pageSize"
          :page-sizes="[10, 20, 50]"
          layout="total, sizes, prev, pager, next, jumper"
          :total="total"
          @size-change="handleSizeChange"
          @current-change="handleCurrentChange"
        />
      </div>
    </el-card>

    <!-- 4. 新增/编辑 弹窗 -->
    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="500px">
      <el-form ref="formRef" :model="formData" :rules="rules" label-width="80px">
        <el-form-item label="用户名" prop="username">
          <el-input v-model="formData.username" placeholder="请输入用户名" />
        </el-form-item>
        <el-form-item label="邮箱" prop="email">
          <el-input v-model="formData.email" placeholder="请输入邮箱" />
        </el-form-item>
        <el-form-item label="角色" prop="role">
          <el-select v-model="formData.role" placeholder="请选择角色">
            <el-option label="管理员" value="admin" />
            <el-option label="普通用户" value="user" />
          </el-select>
        </el-form-item>
        <el-form-item label="状态" prop="status">
          <el-radio-group v-model="formData.status">
            <el-radio :label="1">启用</el-radio>
            <el-radio :label="0">禁用</el-radio>
          </el-radio-group>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false">取消</el-button>
          <el-button type="primary" @click="handleSubmit">确定</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.page-container {
  padding: 0;
}

.search-card {
  margin-bottom: 20px;
}

.pagination-container {
  margin-top: 20px;
  display: flex;
  justify-content: flex-end;
}
</style>
