import axios from 'axios'
import { ElMessage } from 'element-plus'

// 创建 axios 实例
const service = axios.create({
  // ⚠️ 注意：这里换成你 FastAPI 的地址，通常本地是 http://127.0.0.1:8000
  baseURL: 'http://127.0.0.1:8000/api/v1',
  timeout: 5000, // 请求超时时间
})

// 响应拦截器：处理后端返回的结果
service.interceptors.response.use(
  (response) => {
    // 假设 FastAPI 返回格式是 { code: 200, data: ..., msg: ... }
    // 如果你直接返回数据列表，这里可以直接 return response.data
    return response.data
  },
  (error) => {
    console.log('err' + error)
    ElMessage({
      message: error.message || '请求失败',
      type: 'error',
      duration: 5 * 1000,
    })
    return Promise.reject(error)
  },
)

export default service
