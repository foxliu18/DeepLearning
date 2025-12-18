import request from '@/stores/request'

// 1. 获取用户列表
export function getUserList(params) {
  return request({
    url: '/users', // 对应 FastAPI: @app.get("/users")
    method: 'get',
    params, // 传递 page, size, keyword 等参数
  })
}

// 2. 新增用户
export function addUser(data) {
  return request({
    url: '/register', // 对应 FastAPI: @app.post("/users")
    method: 'post',
    data,
  })
}

// 3. 修改用户
export function updateUser(id, data) {
  return request({
    url: `/users/${id}`, // 对应 FastAPI: @app.put("/users/{user_id}")
    method: 'put',
    data,
  })
}

// 4. 删除用户
export function deleteUser(id) {
  return request({
    url: `/users/${id}`, // 对应 FastAPI: @app.delete("/users/{user_id}")
    method: 'delete',
  })
}
